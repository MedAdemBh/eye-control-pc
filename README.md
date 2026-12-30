# Eye Control PC

Control a PC with your eyes and voice, using a normal webcam and microphone.
Everything runs locally: no video or sound leaves the computer.

## Eyes

| Gesture | Action |
|---|---|
| Look somewhere | Move the cursor there |
| Wink left / right | Left / right click |
| Keep left eye closed 0.8 s | Zoom 4x, then wink to click precisely |
| Look above the screen / at the keyboard | Scroll up / down |
| Close both eyes 1.5 s | Pause / resume |

## Voice (English, offline)

close, click, double click, right click, zoom, cancel, scroll up, scroll down,
stop, hold, drop, go back, copy, paste, switch window, minimize, maximize,
keyboard, pause, resume, center, new calibration, exit program

## Run

```
pip install -r requirements.txt
python eye_control.py
```

The first run downloads the face and voice models and takes about 45 seconds
to calibrate. Later runs only need a quick look at one dot.

## How it works

1. MediaPipe finds the face, the irises and the eyelids.
2. A ridge regression, trained during calibration, maps iris and head position
   to a screen position. It is then tested on 4 dots it has never seen, and the
   error in pixels is printed.
3. A One Euro filter and a fixation lock remove eye jitter.
4. Winks are compared with your own calibrated winks, so natural blinks do
   nothing.
5. Vosk recognizes a small fixed list of voice commands.

## Test

`python test_simulation.py` runs the app with a simulated user (no camera needed).

## Limits

Webcam gaze tracking can be off by a few centimeters. Use zoom for small buttons.

## Versions

- **v2** eye-controlled cursor, voice commands, zoom, smoother movement
- **v1** head-controlled cursor, wink to click, look up/down to scroll
