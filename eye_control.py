"""
Control the PC with your eyes and voice (normal webcam + microphone).

EYES
  Look somewhere .................. the cursor goes there
  Wink left / right ............... left / right click
  Keep left eye closed 0.8 s ...... ZOOM: the area gets 4x bigger, look at the
                                    target and wink again to click precisely
                                    (hold the wink again = double click)
  Look above screen / at keyboard . scroll up / down
  Close both eyes 1.5 s ........... pause / resume
  Move the real mouse ............. your hand takes over for a moment

VOICE (English, offline)
  close, click, double click, right click, zoom, cancel, scroll up, scroll down,
  stop, hold, drop, go back, copy, paste, switch window, minimize, maximize,
  keyboard, pause, resume, center, new calibration, exit program

KEYS (small camera window selected)
  SPACE pause   R fix drift   C new calibration   Q or ESC quit

Install:  pip install mediapipe opencv-python pyautogui pillow vosk sounddevice
Run:      python eye_control.py
"""
import collections
import json
import math
import os
import queue
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- settings
CAMERA_INDEX = 0
GLIDE_S = 0.07            # cursor easing: bigger = smoother but slower
STICKY = 0.035            # ignore eye jitter smaller than this part of the screen
WINK_MIN_S = 0.20         # shorter winks are ignored
HOLD_S = 0.80             # long wink
PAUSE_HOLD_S = 1.5
SCROLL_DELAY_S = 0.6
SCROLL_EVERY_S = 0.08
ZOOM = 4
ZOOM_TIMEOUT_S = 12.0
HAND_S = 1.5              # eyes wait this long after you touch the mouse
TRIGGER = 0.6             # how much of your calibrated wink is required
VOICE = True
VOICE_CONFIDENCE = 0.7

HERE = Path(__file__).resolve().parent
PROFILE_PATH = HERE / "eye_profile.json"
MODEL_PATH = HERE / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
FULL, PREVIEW = "Eye control - screen", "Eye control"


@dataclass
class Obs:
    """What one camera frame tells us."""
    feats: np.ndarray  # iris x, iris y, lid gap, look score, yaw, pitch, head x,y,z
    wink: float        # left eye closure minus right eye closure
    closed: float      # closure of the more open eye (high = both closed)


# -------------------------------------------------------------- gaze model
class GazeModel:
    """Ridge regression from eye + head features to a screen position (0..1)."""

    def __init__(self, mean, std, weights, offset=(0.0, 0.0)):
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.weights, self.offset = np.asarray(weights), np.asarray(offset, float)

    @staticmethod
    def _design(z):
        z = np.clip(z, -4, 4)
        x, y = z[:, :1], z[:, 1:2]
        return np.hstack([np.ones((len(z), 1)), z, x * x, y * y, x * y])

    @classmethod
    def fit(cls, feats, targets, ridge=0.01):
        feats, targets = np.asarray(feats), np.asarray(targets)
        mean, std = feats.mean(0), feats.std(0) + 1e-6
        a = cls._design((feats - mean) / std)
        penalty = ridge * len(a) * np.eye(a.shape[1])
        penalty[0, 0] = 0
        return cls(mean, std, np.linalg.solve(a.T @ a + penalty, a.T @ targets))

    def predict(self, feats):
        z = (np.atleast_2d(feats) - self.mean) / self.std
        return self._design(z) @ self.weights + self.offset


# ------------------------------------------------------------- calibration
DOTS = [(.5, .5), (.06, .06), (.94, .06), (.94, .94), (.06, .94),
        (.5, .06), (.94, .5), (.5, .94), (.06, .5)]
CHECKS = [(.28, .28), (.72, .72), (.72, .28), (.28, .72)]


@dataclass
class Step:
    kind: str           # dot, head, check, gesture, center
    name: str
    text: str
    pos: tuple
    settle: float
    record: float


def full_steps():
    c = (.5, .5)
    return (
        [Step("dot", f"dot{i}", "Look at the dot, head still", p, .9, .9)
         for i, p in enumerate(DOTS)]
        + [Step("head", "head", "Keep looking at the dot, SLOWLY turn your head around",
                c, 1.5, 6.0)]
        + [Step("check", f"check{i}", "Look at the dot (accuracy test)", p, .9, .7)
           for i, p in enumerate(CHECKS)]
        + [Step("gesture", n, t, c, 2.2, 1.2) for n, t in (
            ("left", "Close your LEFT eye only"),
            ("right", "Close your RIGHT eye only"),
            ("shut", "Close BOTH eyes until the beep"),
            ("up", "Look ABOVE the screen until the beep"),
            ("down", "Look at the KEYBOARD until the beep"))])


def center_steps():
    return [Step("center", "center", "Look at the dot", (.5, .5), 1.0, .8)]


class Calibrator:
    def __init__(self, steps, beep=lambda: None):
        self.steps, self.beep = steps, beep
        self.i, self.t0, self.data = 0, None, {s.name: [] for s in steps}

    @property
    def step(self):
        return self.steps[self.i]

    def feed(self, obs, t):
        """Returns True when every step is recorded."""
        s = self.step
        if self.t0 is None or obs is None:  # no face: start this step again
            self.t0 = t
            self.data[s.name] = []
            return False
        if t - self.t0 >= s.settle:
            self.data[s.name].append(obs)
        if t - self.t0 >= s.settle + s.record and len(self.data[s.name]) >= 6:
            if s.kind == "gesture":
                self.beep()
            self.i, self.t0 = self.i + 1, t
            if self.i == len(self.steps):
                self.i -= 1
                return True
        return False


def clean(samples):
    """Drop blinks and glances away inside one recording."""
    closed = np.array([o.closed for o in samples])
    eyes = np.array([o.feats[:2] for o in samples])
    dist = np.linalg.norm(eyes - np.median(eyes, 0), axis=1)
    keep = (closed < np.median(closed) + .2) & (dist <= 3 * np.median(dist) + 1e-9)
    return [o for o, k in zip(samples, keep) if k]


def med(samples, field):
    return float(np.median([getattr(o, field) for o in samples]))


class Profile:
    """Everything learned about one user."""

    @classmethod
    def build(cls, cal):
        p, d = cls(), cal.data
        feats, targets, checks = [], [], []
        for s in cal.steps:
            if s.kind in ("dot", "head"):
                for o in (clean(d[s.name]) if s.kind == "dot"
                          else [o for o in d[s.name] if o.closed < .5]):
                    feats.append(o.feats)
                    targets.append(s.pos)
        model = GazeModel.fit(feats, targets)
        errors = []
        for s in cal.steps:
            if s.kind == "check":  # dots the model has never seen
                c = [o.feats for o in clean(d[s.name])]
                errors.append(np.abs(np.median(model.predict(c), 0) - s.pos))
                checks += [(f, s.pos) for f in c]
        p.error = np.mean(errors, 0).tolist()  # part of width, part of height
        p.model = GazeModel.fit(feats + [f for f, _ in checks],
                                targets + [q for _, q in checks])
        p.warnings = []

        n = d["dot0"]
        p.wink0 = med(n, "wink")
        p.left = med(d["left"], "wink") - p.wink0
        p.right = med(d["right"], "wink") - p.wink0
        p.winks_ok = min(abs(p.left), abs(p.right)) > .12 and p.left * p.right < 0
        if not p.winks_ok:
            p.warnings.append("winks not clear: say CLICK instead")

        lids_open = max(med(n, "closed"), med(d["down"], "closed"))
        shut = med(d["shut"], "closed")
        p.shut_ok = shut - lids_open > .1
        p.shut = (lids_open + shut) / 2 if p.shut_ok else .9
        p.blink = lids_open + .35 * (shut - lids_open) if p.shut_ok else .6
        if not p.shut_ok:
            p.warnings.append("closed eyes not clear: say PAUSE instead")

        y = lambda k: float(np.median(p.model.predict([o.feats for o in d[k]])[:, 1]))
        up, down = y("up"), y("down")
        # Halfway between the screen edge and where you really looked.
        p.scroll_up = up / 2 if up < -.08 else None
        p.scroll_down = (1 + down) / 2 if down > 1.08 else None
        if p.scroll_up is None or p.scroll_down is None:
            p.warnings.append("eye scroll partly off: say SCROLL UP / DOWN")
        return p

    def recenter(self, samples):
        got = np.median(self.model.predict([o.feats for o in clean(samples)]), 0)
        self.model.offset = self.model.offset + (.5 - got)

    def wink_side(self, wink, level=TRIGGER):
        if not self.winks_ok:
            return 0
        v = wink - self.wink0
        return 1 if v / self.left >= level else -1 if v / self.right >= level else 0

    def save(self, path):
        out = {k: v for k, v in vars(self).items() if k != "model"}
        out["model"] = {k: v.tolist() for k, v in vars(self.model).items()}
        path.write_text(json.dumps(out))

    @classmethod
    def load(cls, path):
        p, data = cls(), json.loads(path.read_text())
        p.model = GazeModel(**data.pop("model"))
        vars(p).update(data)
        return p


# --------------------------------------------------------------- smoothing
class OneEuro:
    """Strong smoothing when the eye is still, almost none when it jumps."""

    def __init__(self, min_cutoff=.8, beta=.004):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.x = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        r = 2 * math.pi * cutoff * dt
        return r / (r + 1)

    def __call__(self, x, t):
        if self.x is None or t - self.t > .5:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.dx = self.dx + self._alpha(1., dt) * ((x - self.x) / dt - self.dx)
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        self.x, self.t = self.x + self._alpha(cutoff, dt) * (x - self.x), t
        return self.x


class Steady:
    """Keeps the point fixed while you look at one thing."""

    def __init__(self, radius):
        self.radius, self.filter, self.fix = radius, OneEuro(), None

    def __call__(self, p, t):
        f = self.filter(np.asarray(p, float), t)
        if self.fix is None or np.linalg.norm(f - self.fix) > self.radius:
            self.fix = f
        else:
            self.fix = self.fix + .04 * (f - self.fix)
        return self.fix


# --------------------------------------------------------- gesture decisions
class Controller:
    """Turns observations into events. No camera or mouse, so it is testable."""

    def __init__(self, profile, size):
        self.p, self.size = profile, np.array(size, float)
        self.paused = False
        self.reset()

    def reset(self):
        self.steady = Steady(STICKY * float(np.linalg.norm(self.size)))
        self.history = collections.deque(maxlen=40)
        self.freeze_t, self.resume_t = None, 0.0
        self.wink, self.wink_t, self.wink_done = 0, 0.0, False
        self.shut_t, self.shut_done = None, False
        self.look, self.look_t, self.scroll_t = 0, 0.0, 0.0

    def _before_freeze(self):
        """Closing an eye pulls the gaze away, so go back to just before it."""
        limit = self.freeze_t - .12
        for t, fix in reversed(self.history):
            if t <= limit:
                return fix
        return self.history[0][1] if self.history else None

    def update(self, o, t, allow_scroll=True):
        p, events = self.p, []
        shut = p.shut_ok and o.closed > p.shut
        if o.closed > p.blink or p.wink_side(o.wink, .35):
            if self.freeze_t is None:
                self.freeze_t = t
                fix = self._before_freeze()
                if fix is not None and not self.paused:
                    self.steady.fix = fix
                    events.append(("look", *fix))
            self.resume_t = t + .12
            self.look = 0
        elif t >= self.resume_t:
            self.freeze_t = None

        if shut:
            self.wink = 0
            if self.shut_t is None:
                self.shut_t = t
            elif not self.shut_done and t - self.shut_t >= PAUSE_HOLD_S:
                self.shut_done, self.paused = True, not self.paused
                events.append(("paused", self.paused))
            return events
        self.shut_t, self.shut_done = None, False
        if self.paused:
            self.wink = 0
            return events

        side = p.wink_side(o.wink)
        if side != self.wink:
            if self.wink and not side and not self.wink_done \
                    and t - self.wink_t >= WINK_MIN_S:
                events.append(("click", "left" if self.wink == 1 else "right"))
            self.wink, self.wink_t, self.wink_done = side, t, False
        elif side == 1 and not self.wink_done and t - self.wink_t >= HOLD_S:
            self.wink_done = True
            events.append(("long",))
        if self.freeze_t is not None:
            return events

        x, y = p.model.predict(o.feats)[0]
        look = 0
        if allow_scroll:
            if p.scroll_up is not None and y < p.scroll_up:
                look = 1
            elif p.scroll_down is not None and y > p.scroll_down:
                look = -1
        if look != self.look:
            self.look, self.look_t = look, t
        if look:  # the cursor stays on the page that is being scrolled
            held = t - self.look_t - SCROLL_DELAY_S
            if held >= 0 and t - self.scroll_t >= SCROLL_EVERY_S:
                self.scroll_t = t
                events.append(("scroll", look, min(1 + held, 3)))
            return events
        point = np.clip([x, y], 0, 1) * (self.size - 1)
        fix = self.steady(point, t)
        self.history.append((t, fix))
        events.append(("look", *fix))
        return events


# ------------------------------------------------------------------- mouse
class Mouse:
    """Glides to the target in its own thread, independent of camera speed."""

    def __init__(self):
        import pyautogui
        pyautogui.PAUSE = 0
        pyautogui.FAILSAFE = False  # corners are normal targets for the eyes
        self.gui, self.lock = pyautogui, threading.RLock()
        self.size = tuple(pyautogui.size())
        self.target = self.pos = self.last_set = None
        self.hand_until, self.dragging, self.running = 0.0, False, True
        self.lines = 0.0
        threading.Thread(target=self._glide, daemon=True).start()

    def _set(self, p):
        x = int(min(max(round(p[0]), 0), self.size[0] - 1))
        y = int(min(max(round(p[1]), 0), self.size[1] - 1))
        if (x, y) != self.last_set:
            self.gui.moveTo(x, y)
            self.last_set = (x, y)

    def _glide(self):
        before = time.perf_counter()
        while self.running:
            time.sleep(1 / 120)
            now = time.perf_counter()
            dt, before = now - before, now
            with self.lock:
                if self.target is None:
                    self.last_set = None
                    continue
                here = tuple(self.gui.position())
                if self.last_set and math.dist(here, self.last_set) > 12:
                    self.hand_until = now + HAND_S
                if self.last_set is None or now < self.hand_until:
                    self.last_set, self.pos = here, np.array(here, float)
                    if now < self.hand_until:
                        continue
                self.pos = self.pos + (self.target - self.pos) * (1 - math.exp(-dt / GLIDE_S))
                self._set(self.pos)

    def look(self, x, y):
        with self.lock:
            self.target = np.array([x, y], float)

    def release(self):
        with self.lock:
            self.target = None

    def click(self, button="left", times=1, at=None):
        with self.lock:
            if at is None and time.perf_counter() >= self.hand_until:
                at = self.target
            if at is not None:
                self.pos = np.array(at, float)
                self._set(self.pos)
            self.gui.click(button=button, clicks=times, interval=.08 if times > 1 else 0)

    def drag(self, on):
        with self.lock:
            if on != self.dragging:
                (self.gui.mouseDown if on else self.gui.mouseUp)()
                self.dragging = on

    def scroll(self, direction, strength=1.0):
        unit = 40 if sys.platform == "win32" else .4
        with self.lock:
            self.lines += direction * strength * unit
            whole = int(self.lines)
            self.lines -= whole
            if whole:
                self.gui.scroll(whole)

    def keys(self, *names):
        with self.lock:
            self.gui.hotkey(*names)

    def grab(self, box):
        with self.lock:
            shot = self.gui.screenshot(region=box)
        return np.array(shot.convert("RGB"))[:, :, ::-1].copy()

    def stop(self):
        self.drag(False)
        self.running = False


def close_window(mouse):
    """Closes the active window. The app itself still asks about unsaved work."""
    if sys.platform != "win32":
        mouse.keys(*(("command", "w") if sys.platform == "darwin" else ("alt", "f4")))
        return "closed"
    import ctypes
    from ctypes import wintypes
    user = ctypes.WinDLL("user32")
    user.GetForegroundWindow.restype = wintypes.HWND
    user.GetClassNameW.argtypes = user.GetWindowTextW.argtypes = (
        wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
    user.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT,
                                  wintypes.WPARAM, wintypes.LPARAM)
    hwnd = user.GetForegroundWindow()
    name, title = ctypes.create_unicode_buffer(256), ctypes.create_unicode_buffer(256)
    if hwnd:
        user.GetClassNameW(hwnd, name, 256)
        user.GetWindowTextW(hwnd, title, 256)
    if not hwnd or title.value in (FULL, PREVIEW) or name.value in (
            "Progman", "WorkerW", "Shell_TrayWnd"):
        return "click a window first"
    user.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
    return "closed"


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(900, 90)
    else:
        print("\a", end="", flush=True)


# ------------------------------------------------------------------- voice
COMMANDS = ["close", "click", "double click", "right click", "zoom", "cancel",
            "scroll up", "scroll down", "stop", "hold", "drop", "go back", "copy",
            "paste", "switch window", "minimize", "maximize", "keyboard", "pause",
            "resume", "center", "new calibration", "exit program"]


def parse_command(result):
    """Accept only an exact, confident command, never one inside a sentence."""
    text = result.get("text", "").strip()
    words = result.get("result", [])
    if text not in COMMANDS or not words:
        return None
    return text if min(w["conf"] for w in words) >= VOICE_CONFIDENCE else None


class Voice:
    def __init__(self):
        self.commands, self.status = queue.Queue(), "voice loading"
        if VOICE:
            threading.Thread(target=self._run, daemon=True).start()
        else:
            self.status = "voice off"

    def _run(self):
        try:
            import sounddevice
            import vosk
            vosk.SetLogLevel(-1)
            model = vosk.Model(lang="en-us")  # downloads about 40 MB once
            rec = vosk.KaldiRecognizer(model, 16000, json.dumps(COMMANDS + ["[unk]"]))
            rec.SetWords(True)
            audio = queue.Queue()
            with sounddevice.RawInputStream(
                    samplerate=16000, blocksize=1600, dtype="int16", channels=1,
                    callback=lambda data, *_: audio.put(bytes(data))):
                self.status = "voice on"
                while True:
                    if rec.AcceptWaveform(audio.get()):
                        command = parse_command(json.loads(rec.Result()))
                        if command:
                            self.commands.put(command)
        except (Exception, SystemExit) as e:  # eyes still work without a microphone
            self.status = "voice off"
            print("Voice is off:", type(e).__name__, e)

    def get(self):
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None


# ------------------------------------------------------------------ camera
class Camera:
    """Always hands over the newest frame, so lag never builds up."""

    def __init__(self):
        import cv2
        self.cam = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cam.isOpened():
            sys.exit("Camera not found. Close other camera apps or change CAMERA_INDEX.")
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.frames, self.running = queue.Queue(maxsize=1), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cam.read()
            if not ok:
                break
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put(frame)

    def read(self):
        try:
            return self.frames.get(timeout=3)
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        self.thread.join(2)
        self.cam.release()


def make_obs(lm, scores, matrix, w, h):
    """lm: 478 (x, y) landmarks in 0..1; the image is NOT mirrored."""
    pt = lambda i: np.array([lm[i][0] * w, lm[i][1] * h])
    gx, gy, lid = [], [], []
    # iris centre, corner on image left, corner on image right, upper, lower lid
    for iris, a, b, top, bottom in ((468, 33, 133, 159, 145), (473, 362, 263, 386, 374)):
        a, b = pt(a), pt(b)
        width = np.linalg.norm(b - a) + 1e-6
        ax = (b - a) / width
        down = np.array([-ax[1], ax[0]])
        rel = pt(iris) - (a + b) / 2
        gx.append(rel @ ax / width)
        gy.append(rel @ down / width)
        lid.append((pt(bottom) - pt(top)) @ down / width)
    s, m = scores, np.asarray(matrix)
    look = (s["eyeLookUpLeft"] + s["eyeLookUpRight"]
            - s["eyeLookDownLeft"] - s["eyeLookDownRight"]) / 2
    fx, fy, fz = m[:3, 2]  # direction the face points
    feats = np.array([np.mean(gx), np.mean(gy), np.mean(lid), look,
                      math.atan2(fx, fz), math.atan2(fy, math.hypot(fx, fz)),
                      *m[:3, 3]], float)
    left, right = s["eyeBlinkLeft"], s["eyeBlinkRight"]
    return Obs(feats, left - right, min(left, right))


class FaceReader:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_PATH.exists():
            print("Downloading the face model (first run only)...")
            tmp = MODEL_PATH.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.replace(MODEL_PATH)
        self.mp, self.last_ms = mp, -1
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True))

    def read(self, frame, t):
        import cv2
        self.last_ms = max(int(t * 1000), self.last_ms + 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        r = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), self.last_ms)
        if not (r.face_landmarks and r.face_blendshapes
                and r.facial_transformation_matrixes):
            return None
        h, w = frame.shape[:2]
        return make_obs([(p.x, p.y) for p in r.face_landmarks[0]],
                        {c.category_name: c.score for c in r.face_blendshapes[0]},
                        r.facial_transformation_matrixes[0], w, h)


# ----------------------------------------------------------------- display
class Screen:
    def __init__(self, size):
        import cv2
        self.cv, self.size, self.full_open = cv2, size, False
        self.preview_open = False

    def text(self, img, text, y, scale=.6, colour=(255, 255, 255), centre=False):
        cv, font = self.cv, self.cv.FONT_HERSHEY_SIMPLEX
        x = 8
        if centre:
            x = max((img.shape[1] - cv.getTextSize(text, font, scale, 2)[0][0]) // 2, 0)
        cv.putText(img, text, (x, y), font, scale, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(img, text, (x, y), font, scale, colour, 1 if scale < 1 else 2, cv.LINE_AA)

    def full(self, img):
        cv = self.cv
        if not self.full_open:
            cv.namedWindow(FULL, cv.WINDOW_NORMAL)
            cv.setWindowProperty(FULL, cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)
            cv.setWindowProperty(FULL, cv.WND_PROP_TOPMOST, 1)
            self.full_open = True
        cv.imshow(FULL, img)

    def close_full(self):
        if self.full_open:
            self.cv.destroyWindow(FULL)
            self.cv.waitKey(1)
            self.full_open = False

    def dot(self, cal, t, face):
        w, h = self.size
        img, s = np.full((h, w, 3), 30, np.uint8), cal.step
        x, y = int(s.pos[0] * (w - 1)), int(s.pos[1] * (h - 1))
        age = 0 if cal.t0 is None else t - cal.t0
        rec = age >= s.settle
        colour = (90, 230, 90) if rec else (0, 200, 255)
        if s.kind != "gesture":
            r = 8 if rec else int(8 + 26 * (1 - age / s.settle))
            self.cv.circle(img, (x, y), r, colour, -1, self.cv.LINE_AA)
            self.cv.circle(img, (x, y), 3, (0, 0, 0), -1, self.cv.LINE_AA)
        label = s.text if face else "I cannot see your face"
        ty = h // 2 + (0 if s.kind == "gesture" else -90)
        self.text(img, label, ty, 1.1, colour, True)
        self.text(img, f"{cal.i + 1} / {len(cal.steps)}    ESC quits", ty + 45, .6, centre=True)
        self.full(img)

    def zoom(self, picture):
        img = self.cv.resize(picture, self.size, interpolation=self.cv.INTER_CUBIC)
        self.text(img, "ZOOM: look at the target, wink to click. Say CANCEL to leave.",
                  40, .9, (0, 255, 255), True)
        self.full(img)

    def preview(self, frame, status, note, colour):
        cv = self.cv
        img = cv.resize(cv.flip(frame, 1), (320, 180))
        self.text(img, status, 22, .55, colour)
        self.text(img, note, 170, .45)
        if not self.preview_open:
            cv.namedWindow(PREVIEW)
            cv.setWindowProperty(PREVIEW, cv.WND_PROP_TOPMOST, 1)
            cv.moveWindow(PREVIEW, self.size[0] - 340, self.size[1] - 270)
            self.preview_open = True
        cv.imshow(PREVIEW, img)

    def key(self):
        return self.cv.waitKey(1) & 0xFF

    def preview_closed(self):
        return self.preview_open and \
            self.cv.getWindowProperty(PREVIEW, self.cv.WND_PROP_VISIBLE) < 1

    def stop(self):
        self.cv.destroyAllWindows()


# --------------------------------------------------------------------- app
class App:
    def __init__(self, camera, reader, mouse, voice, screen,
                 clock=time.monotonic, sleep=time.sleep, profile_path=PROFILE_PATH):
        self.camera, self.reader, self.mouse = camera, reader, mouse
        self.voice, self.screen = voice, screen
        self.clock, self.sleep, self.path = clock, sleep, profile_path
        self.start = clock()
        self.profile = self.ctrl = self.zoom_box = None
        self.zoom_t = self.note_t = 0.0
        self.auto_scroll, self.scroll_t, self.note = 0, 0.0, ""
        self.quit = False
        try:
            self.profile = Profile.load(profile_path)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        self.calibrate(quick=self.profile is not None)

    def now(self):
        return self.clock() - self.start

    def say(self, note):
        self.note, self.note_t = note, self.now()

    # ---- calibration
    def calibrate(self, quick=False):
        self.leave_zoom()
        self.auto_scroll = 0
        self.mouse.drag(False)
        self.mouse.release()
        self.cal = Calibrator(center_steps() if quick else full_steps(), beep)

    def finish_calibration(self):
        if self.cal.steps[0].kind == "center":
            self.profile.recenter(self.cal.data["center"])
            self.say("ready")
        else:
            try:
                self.profile = Profile.build(self.cal)
            except (np.linalg.LinAlgError, ValueError):
                print("Calibration failed, starting again.")
                return self.calibrate()
            w, h = self.mouse.size
            ex, ey = self.profile.error
            print(f"Accuracy on 4 unseen dots: {ex * w:.0f} px sideways, "
                  f"{ey * h:.0f} px up/down")
            for warning in self.profile.warnings:
                print("Calibration:", warning)
            self.say((self.profile.warnings or [f"error {ex * w:.0f} x {ey * h:.0f} px"])[0])
        self.profile.save(self.path)
        self.cal = None
        self.ctrl = Controller(self.profile, self.mouse.size)
        self.screen.close_full()

    # ---- zoom
    def enter_zoom(self):
        if self.zoom_box or self.mouse.target is None:
            return
        w, h = self.mouse.size
        zw, zh = w // ZOOM, h // ZOOM
        x, y = self.mouse.target
        left = int(min(max(x - zw / 2, 0), w - zw))
        top = int(min(max(y - zh / 2, 0), h - zh))
        picture = self.mouse.grab((left, top, zw, zh))
        self.zoom_box, self.zoom_t, self.auto_scroll = (left, top, zw, zh), self.now(), 0
        self.screen.zoom(picture)

    def leave_zoom(self):
        if self.zoom_box:
            self.zoom_box = None
            self.screen.close_full()

    def click(self, button="left", times=1):
        self.auto_scroll = 0
        at = None
        if self.zoom_box:
            left, top, zw, zh = self.zoom_box
            w, h = self.mouse.size
            x, y = self.mouse.target
            at = (left + x * zw / w, top + y * zh / h)
            self.leave_zoom()
            self.sleep(.15)  # let the real window come back
        self.mouse.click(button, times, at)
        self.say(f"{'double ' if times > 1 else ''}{button} click")

    # ---- actions
    def on_event(self, e):
        kind = e[0]
        if kind == "look":
            self.mouse.look(e[1], e[2])
        elif kind == "click":
            self.click(e[1])
        elif kind == "long":
            self.click(times=2) if self.zoom_box else self.enter_zoom()
        elif kind == "scroll":
            self.auto_scroll = 0
            self.mouse.scroll(e[1], e[2])
        elif kind == "paused":
            self.set_pause(e[1])
            beep()

    def set_pause(self, on):
        self.ctrl.paused = on
        self.auto_scroll = 0
        self.leave_zoom()
        if on:
            self.mouse.drag(False)
            self.mouse.release()

    def on_command(self, c):
        if c == "exit program":
            self.quit = True
        elif self.cal:
            return
        elif c == "resume":
            self.set_pause(False)
        elif self.ctrl.paused:
            return
        elif c == "pause":
            self.set_pause(True)
        elif c in ("cancel", "stop"):
            self.auto_scroll = 0
            self.leave_zoom()
        elif c == "click":
            self.click()
        elif c == "double click":
            self.click(times=2)
        elif c == "right click":
            self.click("right")
        elif c == "zoom":
            self.enter_zoom()
        elif c == "center":
            self.calibrate(quick=True)
        elif c == "new calibration":
            self.calibrate()
        else:
            self.leave_zoom()  # the commands below act on the real window
            m, mac = self.mouse, sys.platform == "darwin"
            mod = "command" if mac else "ctrl"
            if c == "close":
                return self.say(close_window(m))
            if c in ("scroll up", "scroll down"):
                self.auto_scroll = 1 if c == "scroll up" else -1
            elif c in ("hold", "drop"):
                m.drag(c == "hold")
            elif c in ("copy", "paste"):
                m.keys(mod, "c" if c == "copy" else "v")
            elif c == "go back":
                m.keys(*(("command", "[") if mac else ("alt", "left")))
            elif c == "switch window":
                m.keys(mod if mac else "alt", "tab")
            elif c == "minimize":
                m.keys(*(("command", "m") if mac else ("win", "down")))
            elif c == "maximize":
                m.keys(*(("ctrl", "command", "f") if mac else ("win", "up")))
            elif c == "keyboard":
                if sys.platform != "win32":
                    return self.say("keyboard: Windows only")
                os.startfile("osk.exe")
        self.say(c)

    def on_key(self, k):
        if k in (27, ord("q")):
            self.quit = True
        elif k == ord("c"):
            self.calibrate()
        elif k == ord("r") and self.profile:
            self.calibrate(quick=True)
        elif k == ord(" ") and self.ctrl and not self.cal:
            self.set_pause(not self.ctrl.paused)

    # ---- one camera frame
    def tick(self):
        frame = self.camera.read()
        if frame is None:
            print("Camera stopped.")
            self.quit = True
            return
        t = self.now()
        obs = self.reader.read(frame, t)
        if self.cal:
            if self.cal.feed(obs, t):
                self.finish_calibration()
            else:
                self.screen.dot(self.cal, t, obs is not None)
        elif obs is None:
            self.ctrl.reset()  # keeps the paused state
        else:
            for e in self.ctrl.update(obs, t, allow_scroll=not self.zoom_box):
                self.on_event(e)
        if self.auto_scroll and t - self.scroll_t >= SCROLL_EVERY_S:
            self.scroll_t = t
            self.mouse.scroll(self.auto_scroll, 1.2)
        if self.zoom_box and t - self.zoom_t > ZOOM_TIMEOUT_S:
            self.leave_zoom()
        command = self.voice.get()
        if command:
            self.on_command(command)
        if not self.cal and not self.quit:
            paused = self.ctrl.paused
            status = "PAUSED" if paused else "NO FACE" if obs is None else "ACTIVE"
            note = self.note if t - self.note_t < 2 else self.voice.status
            self.screen.preview(frame, status, note,
                                (80, 80, 255) if status != "ACTIVE" else (90, 230, 90))
            if self.screen.preview_closed():
                self.quit = True
        self.on_key(self.screen.key())

    def run(self):
        try:
            while not self.quit:
                self.tick()
        finally:
            self.mouse.stop()
            self.camera.stop()
            self.screen.stop()


if __name__ == "__main__":
    reader = FaceReader()
    mouse = Mouse()  # before any window, so Windows display scaling is right
    App(Camera(), reader, mouse, Voice(), Screen(mouse.size)).run()
