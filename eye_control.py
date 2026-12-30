"""
Hands-free PC control with a normal webcam.

  Turn / tilt head ........ move the cursor (further = faster, centre = stop)
  Wink left eye ........... left click   (keep it closed 0.8 s = double click)
  Wink right eye .......... right click
  Look up / down, head still ... scroll up / down
  Close BOTH eyes 1.5 s ... pause / resume
  Natural blinks .......... ignored

Keys (camera window selected):  SPACE pause   C recalibrate   Q quit

Install:  pip install mediapipe opencv-python pyautogui
Run:      python eye_control.py
"""
import math
import statistics
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------- settings
CAMERA_INDEX = 0
DEAD_ZONE_DEG = 4.0        # head movement ignored around the centre
CURSOR_GAIN = 25.0         # bigger = faster cursor
CURSOR_MAX_SPEED = 1400.0  # pixels per second
HEAD_SMOOTHING = 0.35      # 0..1, lower = smoother but slower to react
WINK_MIN_S = 0.20          # shorter winks are ignored
DOUBLE_CLICK_S = 0.80
PAUSE_HOLD_S = 1.5
SCROLL_DELAY_S = 0.5       # look up/down this long before scrolling starts
SCROLL_EVERY_S = 0.12
TRIGGER = 0.6              # how much of your calibrated gesture is required

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"


@dataclass
class Signals:
    yaw: float     # degrees, + = head turned to the user's left
    pitch: float   # degrees, + = head up
    wink: float    # left eye closure minus right eye closure
    closed: float  # closure of the more open eye (high = both closed)
    gaze: float    # + = eyes up, - = eyes down


def median_signals(samples):
    return Signals(*(statistics.median(getattr(s, f) for s in samples)
                     for f in ("yaw", "pitch", "wink", "closed", "gaze")))


# ------------------------------------------------------------- calibration
STEPS = [
    ("neutral", "Look at the middle of the screen"),
    ("left", "Close your LEFT eye only"),
    ("right", "Close your RIGHT eye only"),
    ("up", "Head still, eyes ABOVE the screen"),
    ("down", "Head still, eyes on the KEYBOARD"),
    ("shut", "Close BOTH eyes until the beep"),
]


class Calibration:
    """Learns how much *your* face changes for each gesture."""

    def __init__(self, m):
        n = m["neutral"]
        self.yaw0, self.pitch0 = n.yaw, n.pitch
        self.wink0, self.gaze0 = n.wink, n.gaze
        self.wink_left = m["left"].wink - n.wink
        self.wink_right = m["right"].wink - n.wink
        self.gaze_up = m["up"].gaze - n.gaze
        self.gaze_down = m["down"].gaze - n.gaze
        self.warnings = []

        # The two winks must push the signal in opposite directions.
        self.winks_ok = (min(abs(self.wink_left), abs(self.wink_right)) > 0.12
                         and self.wink_left * self.wink_right < 0)
        if not self.winks_ok:
            self.warnings.append("winks not clear: clicking is OFF")
        self.scroll_ok = (min(abs(self.gaze_up), abs(self.gaze_down)) > 0.10
                          and self.gaze_up * self.gaze_down < 0)
        if not self.scroll_ok:
            self.warnings.append("eyes up/down not clear: scrolling is OFF")

        # Looking down also lowers the eyelids, so it must not count as shut.
        lids_open = max(n.closed, m["down"].closed)
        shut = m["shut"].closed
        self.shut_level = (lids_open + shut) / 2 if shut - lids_open > 0.1 else None
        if self.shut_level is None:
            self.warnings.append("closed eyes not clear: use SPACE to pause")

    @staticmethod
    def _pick(value, first, second):
        """+1 if value matches gesture `first`, -1 for `second`, else 0."""
        if value / first >= TRIGGER:
            return 1
        if value / second >= TRIGGER:
            return -1
        return 0

    def wink_side(self, s):
        if not self.winks_ok:
            return 0
        return self._pick(s.wink - self.wink0, self.wink_left, self.wink_right)

    def gaze_dir(self, s):
        if not self.scroll_ok:
            return 0
        return self._pick(s.gaze - self.gaze0, self.gaze_up, self.gaze_down)

    def is_shut(self, s):
        return self.shut_level is not None and s.closed > self.shut_level


# --------------------------------------------------------- gesture decisions
class Controller:
    """Turns signals into actions. No camera or mouse here, so it is testable."""

    def __init__(self, cal):
        self.cal = cal
        self.paused = False
        self.reset()

    def reset(self):
        self.last_t = None
        self.yaw = self.pitch = 0.0
        self.wink = 0
        self.wink_t = 0.0
        self.wink_done = False
        self.shut_t = None
        self.shut_done = False
        self.look = 0
        self.look_t = self.scroll_t = 0.0

    def update(self, s, t):
        actions = []
        dt = 0.0 if self.last_t is None else min(t - self.last_t, 0.1)
        self.last_t = t
        a = HEAD_SMOOTHING
        self.yaw += a * (s.yaw - self.cal.yaw0 - self.yaw)
        self.pitch += a * (s.pitch - self.cal.pitch0 - self.pitch)

        # Both eyes shut: cancels any wink, long hold toggles pause.
        if self.cal.is_shut(s):
            self.wink, self.look = 0, 0
            if self.shut_t is None:
                self.shut_t = t
            elif not self.shut_done and t - self.shut_t >= PAUSE_HOLD_S:
                self.paused = not self.paused
                self.shut_done = True
                actions.append(("pause", self.paused))
            return actions
        self.shut_t, self.shut_done = None, False
        if self.paused:
            self.wink = self.look = 0
            return actions

        # Winks. The cursor is frozen meanwhile so the click lands on target.
        side = self.cal.wink_side(s)
        if side != self.wink:
            if self.wink and not side and not self.wink_done \
                    and t - self.wink_t >= WINK_MIN_S:
                actions.append(("click", "left" if self.wink == 1 else "right"))
            self.wink, self.wink_t, self.wink_done = side, t, False
        elif side == 1 and not self.wink_done and t - self.wink_t >= DOUBLE_CLICK_S:
            actions.append(("double", "left"))
            self.wink_done = True
        if side:
            self.look = 0
            return actions

        # Head = joystick.
        angle = math.hypot(self.yaw, self.pitch)
        if angle > DEAD_ZONE_DEG:
            self.look = 0
            speed = min(CURSOR_GAIN * (angle - DEAD_ZONE_DEG) ** 1.5, CURSOR_MAX_SPEED)
            actions.append(("move", -self.yaw / angle * speed * dt,
                            -self.pitch / angle * speed * dt))
            return actions

        # Eyes scroll only while the head is still.
        look = self.cal.gaze_dir(s)
        if look != self.look:
            self.look, self.look_t = look, t
        elif look and t - self.look_t >= SCROLL_DELAY_S \
                and t - self.scroll_t >= SCROLL_EVERY_S:
            self.scroll_t = t
            actions.append(("scroll", look))
        return actions


# ------------------------------------------------------------------- mouse
class Mouse:
    def __init__(self):
        import pyautogui
        pyautogui.PAUSE = 0
        # We clamp to the screen ourselves; hands-free pause replaces failsafe.
        pyautogui.FAILSAFE = False
        self.gui = pyautogui
        self.rx = self.ry = 0.0
        self.notch = 60 if sys.platform == "win32" else 1

    def do(self, action):
        kind = action[0]
        if kind == "move":
            self.rx += action[1]
            self.ry += action[2]
            dx, dy = int(self.rx), int(self.ry)
            self.rx -= dx
            self.ry -= dy
            if dx or dy:
                w, h = self.gui.size()
                x, y = self.gui.position()
                self.gui.moveTo(min(max(x + dx, 0), w - 1), min(max(y + dy, 0), h - 1))
        elif kind == "click":
            self.gui.click(button=action[1])
        elif kind == "double":
            self.gui.doubleClick()
        elif kind == "scroll":
            self.gui.scroll(action[1] * self.notch)


def beep():
    if sys.platform == "win32":
        import winsound
        winsound.Beep(900, 120)
    else:
        print("\a", end="", flush=True)


# ------------------------------------------------------------------ camera
class FaceReader:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not MODEL_PATH.exists():
            print("Downloading the face model (first run only)...")
            tmp = MODEL_PATH.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL, tmp)
            tmp.replace(MODEL_PATH)
        self.mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                # A buffer avoids problems with accents in Windows folder names.
                base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True))
        self.last_ms = -1

    def read(self, rgb, t):
        ms = max(int(t * 1000), self.last_ms + 1)
        self.last_ms = ms
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect_for_video(image, ms)
        if not res.face_blendshapes or not res.facial_transformation_matrixes:
            return None
        b = {c.category_name: c.score for c in res.face_blendshapes[0]}
        return make_signals(b, res.facial_transformation_matrixes[0])


def make_signals(b, matrix):
    # Third column = direction the face points (x: image right, y: up).
    fx, fy, fz = (float(matrix[i][2]) for i in range(3))
    left, right = b["eyeBlinkLeft"], b["eyeBlinkRight"]
    return Signals(
        yaw=math.degrees(math.atan2(fx, fz)),
        pitch=math.degrees(math.atan2(fy, math.hypot(fx, fz))),
        wink=left - right,
        closed=min(left, right),
        gaze=(b["eyeLookUpLeft"] + b["eyeLookUpRight"]
              - b["eyeLookDownLeft"] - b["eyeLookDownRight"]) / 2)


def main():
    import cv2
    window = "Eye control"
    face = FaceReader()
    mouse = Mouse()
    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        sys.exit("Camera not found. Close other camera apps or change CAMERA_INDEX.")
    cv2.namedWindow(window)
    cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)

    start = time.monotonic()
    ctrl = None
    step, step_t, samples, measured = 0, 0.0, [], {}
    event, event_t = "", 0.0

    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                print("Camera stopped.")
                break
            t = time.monotonic() - start
            s = face.read(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
            view = cv2.flip(frame, 1)  # mirror for display only
            colour = (0, 200, 255)

            if s is None:
                text = "No face found"
                step_t, samples = t, []
                if ctrl:
                    ctrl.reset()
            elif ctrl is None:  # calibration: 2 s to get ready, 1.5 s recording
                name, label = STEPS[step]
                elapsed = t - step_t
                if elapsed < 2.0:
                    text = f"{step + 1}/{len(STEPS)} {label}"
                else:
                    text = f"HOLD: {label}"
                    colour = (0, 255, 0)
                    samples.append(s)
                    if elapsed >= 3.5 and len(samples) >= 5:
                        measured[name] = median_signals(samples)
                        beep()
                        step, step_t, samples = step + 1, time.monotonic() - start, []
                        if step == len(STEPS):
                            cal = Calibration(measured)
                            for w in cal.warnings:
                                print("Calibration:", w, "- press C to retry")
                            ctrl = Controller(cal)
                            event = cal.warnings[0] if cal.warnings else "ready"
                            event_t = t + 3
            else:
                for action in ctrl.update(s, t):
                    if action[0] == "pause":
                        beep()
                    else:
                        mouse.do(action)
                    if action[0] != "move":
                        event, event_t = " ".join(map(str, action)), t
                text = "PAUSED" if ctrl.paused else "ACTIVE"
                colour = (0, 0, 255) if ctrl.paused else (0, 255, 0)
                if t - event_t < 1:
                    text += " | " + event

            cv2.putText(view, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            cv2.imshow(window, view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" ") and ctrl:
                ctrl.paused = not ctrl.paused
            if key == ord("c"):
                ctrl, step, step_t, samples, measured = None, 0, t, [], {}
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
