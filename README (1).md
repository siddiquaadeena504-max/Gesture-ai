# GestureFlow-AI — Hand Gesture Control

Control reel/shorts scrolling, air-write on screen, and trigger a falling-stars effect — all with just your webcam and your hand.

## What it does

| Gesture | Action |
|---|---|
| ☝️ Only index finger up | **Draw mode** — draws on screen following your fingertip, like a virtual pen |
| ✌️ Index + middle finger up | **Scroll mode** — move your hand up/down to scroll (simulates the Up/Down arrow keys, which scroll Instagram Reels and YouTube Shorts in the browser) |
| 🖐️ Open palm, held briefly | Clears the drawing canvas |
| ✊ Closed fist | **Falling stars** — colorful stars rain down from the top of the screen while your fist is closed (they keep falling naturally even after you open your hand again) |

## Setup

1. Install Python 3.9–3.12 (mediapipe doesn't yet support the very latest Python versions — 3.12 is safe).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run it:
   ```bash
   python gesture_controller.py
   ```
   The first run downloads a small (~10MB) hand-tracking model automatically.

## "Could not read from webcam" / camera won't open

This version tries multiple camera indices and backends automatically (on Windows it tries DirectShow and Media Foundation), but if it still fails:
- Close any other app using the camera (Zoom, Teams, a browser tab with camera permission, another Python process still holding it open).
- Windows: **Settings > Privacy & security > Camera** — make sure desktop apps are allowed to access the camera.
- Don't run the terminal as Administrator — elevated processes are sometimes blocked from camera access.
- If it's an external webcam, try a different USB port.

## Using it to actually scroll Reels/Shorts

- Open Instagram Reels or YouTube Shorts **in your browser** (not the phone app — this only controls whatever has focus on your computer).
- Click once on the reels/shorts page so it has keyboard focus.
- Bring up the two-finger "scroll" gesture in front of your webcam and move your hand up or down. The script simulates arrow-key presses, which both Reels (web) and Shorts (web) respond to.
- Keep the gesture-control window visible/running in the background — you don't need to look at it while scrolling, just keep your hand in the webcam's view.

If your target app doesn't scroll on arrow keys, open `gesture_controller.py` and swap `pyautogui.press("up"/"down")` for `pyautogui.scroll(amount)` instead — both are wired up the same way, near the `SCROLL_KEY_UP` / `SCROLL_KEY_DOWN` constants at the top of the file.

## Controls (keyboard, while the window is focused)

- `q` — quit
- `c` — clear the drawing canvas
- `s` — save the current drawing as a PNG
- `1` / `2` / `3` / `4` — change ink color (red / green / blue / yellow)
- `+` / `-` — increase / decrease brush thickness
- `SPACE` — toggle scroll simulation on/off (handy while testing drawing without accidentally scrolling)

## How it works (for your portfolio write-up)

- **Hand tracking**: MediaPipe's `HandLandmarker` (Tasks API) detects 21 hand landmarks per frame from the webcam feed.
- **Gesture classification**: for each frame, the script checks which fingertips are above their knuckle joints to decide which fingers are "up," then maps the combination to a mode (`DRAW`, `SCROLL`, `PALM_OPEN`, `FIST`, `IDLE`).
- **Air-writing**: while in `DRAW` mode, it connects the index fingertip's position across consecutive frames with a line on a persistent canvas layer, which is alpha-blended over the live camera feed.
- **Scroll simulation**: while in `SCROLL` mode, it tracks vertical displacement of the hand from a reference point; once it crosses a pixel threshold, it fires a simulated arrow-key press via `pyautogui`, then resets the reference point (so scrolling is discrete, "flick"-like, and won't fire repeatedly per frame).
- **Falling stars**: while in `FIST` mode, new star particles spawn each frame at random x-positions along the top edge, using `cv2.MARKER_STAR`. Every frame, existing stars fall (increment y), rotate slightly, and get removed once they fall off the bottom — they're tracked independently of the gesture, so releasing the fist doesn't make them vanish, they just stop being replenished.

## Known limitations / ideas to extend

- Currently single-hand only (`num_hands=1`) — bump this to 2 in `gesture_control.py` if you want two-handed gestures.
- Gesture thresholds (`SCROLL_MOVE_THRESHOLD`, `SCROLL_COOLDOWN`, `PALM_OPEN_HOLD_SECONDS`) are tuned for a laptop webcam at arm's length — adjust at the top of the file if it feels too sensitive or too sluggish.
- Air-writing draws lines only; adding actual handwriting-to-text recognition (e.g., feeding the canvas through an OCR model) would be a natural next step for a portfolio upgrade.
