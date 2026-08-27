
"""
GestureFlow-AI — Hand Gesture Control
=======================================
Webcam + MediaPipe hand tracking to:
 
  1. SCROLL reels/shorts style apps — hold up index + middle finger,
     move your hand up/down.
  2. AIR-WRITE / draw on screen — hold up just your index finger and
     "draw" in the air like a pen.
  3. FALLING STARS — close your hand into a fist and colorful stars
     rain down from the top of the screen while it's closed.
  4. Open palm, held briefly — clears the drawing canvas.
 
Controls (keyboard, while the window is focused):
  q         - quit
  c         - clear canvas
  s         - save current drawing as PNG
  1/2/3/4   - change ink color (red / green / blue / yellow)
  +/-       - increase / decrease brush thickness
  SPACE     - toggle SCROLL-ONLY mode: while on, only the scroll gesture
              does anything (draw/stars/palm-clear are paused)
 
First run auto-downloads the small MediaPipe hand landmark model (~10MB)
to the same folder as this script.
"""
 
import os
import sys
import time
import random
import urllib.request
 
import cv2
import numpy as np
import pyautogui
 
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python import BaseOptions
 
# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
 
CAM_WIDTH, CAM_HEIGHT = 960, 720
 
# Scroll behaviour
SCROLL_MOVE_THRESHOLD = 45      # pixels of vertical movement needed to trigger a scroll
SCROLL_COOLDOWN = 0.55          # seconds between scroll triggers
SCROLL_KEY_UP = "up"
SCROLL_KEY_DOWN = "down"
SCROLL_WHEEL_AMOUNT = 600        # mouse-wheel "clicks" per trigger — bigger = scrolls further
SCROLL_USE_WHEEL = True          # mouse-wheel scroll (most reliable for Reels/Shorts on web)
SCROLL_USE_ARROW_KEYS = True     # also send Up/Down arrow key as a backup method
 
# Draw / clear behaviour
PALM_OPEN_HOLD_SECONDS = 0.8    # how long an open palm must be held to clear canvas
DRAW_LINE_COLOR = (255, 0, 0)       # blue  (BGR) — the main pen line
DRAW_STAR_COLOR = (203, 192, 255)   # pink  (BGR) — scattered along the drawn path
DRAW_STAR_SPACING = 22          # pixels of travel between each scattered star
DRAW_STAR_SIZE = 10
 
# Falling stars behaviour
STARS_SPAWN_PER_FRAME = 3       # new stars spawned each frame while fist is held
STARS_MAX_ON_SCREEN = 250
STAR_FALL_SPEED_RANGE = (4, 10) # pixels/frame
STAR_SIZE_RANGE = (8, 18)
STAR_COLORS = [
    (0, 0, 255),     # red    (BGR)
    (0, 255, 0),     # green
    (255, 0, 0),     # blue
    (0, 255, 255),   # yellow
    (255, 0, 255),   # magenta
    (255, 255, 0),   # cyan
    (0, 165, 255),   # orange
]
 
# Landmark indices (MediaPipe hand model)
THUMB_TIP, THUMB_IP = 4, 3
INDEX_TIP, INDEX_MCP = 8, 5
MIDDLE_TIP, MIDDLE_MCP = 12, 9
RING_TIP, RING_MCP = 16, 13
PINKY_TIP, PINKY_MCP = 20, 17
WRIST = 0
 
INK_COLORS = {
    "1": (0, 0, 255),
    "2": (0, 255, 0),
    "3": (255, 0, 0),
    "4": (0, 255, 255),
}
 
 
def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading hand landmark model (one-time, ~10MB)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Model downloaded to", MODEL_PATH)
 
 
def open_camera(forced_index=None):
    """
    Try a few camera indices/backends and skip any that return a real
    frame but with no actual image in it (a common symptom of a virtual
    camera like OBS/Zoom being picked up instead of the real webcam,
    especially on machines with more than one capture device).
 
    If forced_index is given, only that index is tried (still across
    backends), skipping the black-frame check — useful once you know
    which index is your real camera from camera_test.py.
    """
    backends = []
    if sys.platform.startswith("win"):
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY]
 
    indices = [forced_index] if forced_index is not None else range(5)
    black_frame_fallback = None
 
    for index in indices:
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    brightness = float(frame.mean())
                    if forced_index is not None or brightness >= 5:
                        print(f"Camera opened on index {index} (backend {backend}), brightness={brightness:.1f}.")
                        return cap
                    # Real frame, but it's black — likely a virtual camera.
                    # Remember it as a fallback but keep looking for a better one.
                    if black_frame_fallback is None:
                        black_frame_fallback = (index, backend)
            cap.release()
 
    if black_frame_fallback is not None:
        print(
            "Only found black/virtual-looking camera feeds (no real webcam image detected).\n"
            "Run camera_test.py to see brightness values per camera index, then run:\n"
            "  python gesture_controller.py <index>\n"
            "to force the correct one."
        )
 
    return None
 
 
def fingers_up(landmarks, handedness_label):
    """
    A finger counts as "up" if its tip is clearly above its own knuckle
    (MCP joint), scaled by the hand's own size so it works whether your
    hand fills the frame or is far from the camera. Comparing to the MCP
    (not the PIP) is more forgiving of a natural, not-perfectly-straight
    finger, which is what was causing ring/pinky to misfire as "up".
    """
    wrist_y = landmarks[WRIST][1]
    middle_mcp_y = landmarks[MIDDLE_MCP][1]
    # Rough hand scale in pixels (wrist to middle-finger knuckle) so the
    # margin adapts to hand distance from the camera.
    hand_scale = max(abs(wrist_y - middle_mcp_y), 30)
    margin = hand_scale * 0.15
 
    up = {}
    up["index"] = landmarks[INDEX_TIP][1] < landmarks[INDEX_MCP][1] - margin
    up["middle"] = landmarks[MIDDLE_TIP][1] < landmarks[MIDDLE_MCP][1] - margin
    up["ring"] = landmarks[RING_TIP][1] < landmarks[RING_MCP][1] - margin
    up["pinky"] = landmarks[PINKY_TIP][1] < landmarks[PINKY_MCP][1] - margin
 
    if handedness_label == "Right":
        up["thumb"] = landmarks[THUMB_TIP][0] < landmarks[THUMB_IP][0]
    else:
        up["thumb"] = landmarks[THUMB_TIP][0] > landmarks[THUMB_IP][0]
 
    return up
 
 
def classify_gesture(up):
    count = sum(up.values())
    # SCROLL: index + middle up, ring + pinky down — thumb ignored since
    # its up/down reading is the least reliable of the five.
    if up["index"] and up["middle"] and not up["ring"] and not up["pinky"]:
        return "SCROLL"
    # DRAW: only index up.
    if up["index"] and not up["middle"] and not up["ring"] and not up["pinky"]:
        return "DRAW"
    if count >= 4:
        return "PALM_OPEN"
    if count == 0:
        return "FIST"
    return "IDLE"
 
 
class Star:
    __slots__ = ("x", "y", "speed", "size", "color", "angle", "spin")
 
    def __init__(self, w):
        self.x = random.randint(0, w - 1)
        self.y = -10
        self.speed = random.uniform(*STAR_FALL_SPEED_RANGE)
        self.size = random.randint(*STAR_SIZE_RANGE)
        self.color = random.choice(STAR_COLORS)
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-6, 6)
 
    def update(self):
        self.y += self.speed
        self.angle += self.spin
 
    def draw(self, img):
        cv2.drawMarker(
            img,
            (int(self.x), int(self.y)),
            self.color,
            markerType=cv2.MARKER_STAR,
            markerSize=self.size,
            thickness=2,
        )
 
 
def main():
    ensure_model()
 
    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(options)
 
    forced_index = None
    if len(sys.argv) > 1:
        try:
            forced_index = int(sys.argv[1])
            print(f"Forcing camera index {forced_index} as requested.")
        except ValueError:
            print(f"Ignoring invalid camera index argument: {sys.argv[1]!r}")
 
    cap = open_camera(forced_index)
    if cap is None:
        print(
            "\nCould not open the webcam.\n"
            "Things to check:\n"
            "  1. Close any other app using the camera (Zoom, Teams, browser tab, another Python process).\n"
            "  2. Windows: Settings > Privacy & security > Camera > allow desktop apps to access the camera.\n"
            "  3. If you have more than one camera, this script already tries indices 0, 1, 2 — "
            "unplug/replug or try a different USB port if it's external.\n"
            "  4. Try running as a normal user (not elevated/admin) — camera access can be blocked when elevated.\n"
        )
        return
 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
 
    canvas = None
    prev_draw_point = None
    last_star_point = None
    scroll_ref_y = None
    last_scroll_time = 0.0
    palm_open_since = None
    ink_color = DRAW_LINE_COLOR
    brush_thickness = 6
    scroll_only_mode = False
    frame_timestamp_ms = 0
    stars = []
 
    print(
        "Starting...\n"
        "IMPORTANT: click on your Reels/Shorts browser tab so it has keyboard/mouse focus\n"
        "BEFORE you do the scroll gesture — the scroll is sent to whichever window is\n"
        "currently focused, not to this camera window. This webcam window can keep\n"
        "running in the background/unfocused; your hand is still tracked either way."
    )
    print("Press 'q' in the video window to quit.")
 
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            print("Lost the camera feed. Stopping.")
            break
 
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        if canvas is None:
            canvas = np.zeros((h, w, 3), dtype=np.uint8)
 
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_timestamp_ms += 33
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
 
        mode = "NO HAND"
 
        if result.hand_landmarks:
            hand_lms = result.hand_landmarks[0]
            handedness_label = result.handedness[0][0].category_name if result.handedness else "Right"
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
 
            up = fingers_up(points, handedness_label)
            mode = classify_gesture(up)
            if scroll_only_mode and mode != "SCROLL":
                mode = "IDLE"  # scroll-only mode: ignore every other gesture
 
            debug_text = "T:{} I:{} M:{} R:{} P:{}".format(
                int(up["thumb"]), int(up["index"]), int(up["middle"]),
                int(up["ring"]), int(up["pinky"]),
            )
 
            for p in points:
                cv2.circle(frame, p, 3, (200, 200, 200), -1)
 
            index_tip_pt = points[INDEX_TIP]
            middle_tip_pt = points[MIDDLE_TIP]
 
            # --- DRAW (blue line + scattered pink stars along the path) ---
            if mode == "DRAW":
                if prev_draw_point is not None:
                    cv2.line(canvas, prev_draw_point, index_tip_pt, ink_color, brush_thickness)
                if last_star_point is None:
                    last_star_point = index_tip_pt
                    cv2.drawMarker(canvas, index_tip_pt, DRAW_STAR_COLOR,
                                    markerType=cv2.MARKER_STAR, markerSize=DRAW_STAR_SIZE, thickness=2)
                else:
                    dist = ((index_tip_pt[0] - last_star_point[0]) ** 2
                            + (index_tip_pt[1] - last_star_point[1]) ** 2) ** 0.5
                    if dist >= DRAW_STAR_SPACING:
                        cv2.drawMarker(canvas, index_tip_pt, DRAW_STAR_COLOR,
                                        markerType=cv2.MARKER_STAR, markerSize=DRAW_STAR_SIZE, thickness=2)
                        last_star_point = index_tip_pt
                prev_draw_point = index_tip_pt
                cv2.circle(frame, index_tip_pt, 10, ink_color, -1)
            else:
                prev_draw_point = None
                last_star_point = None
 
            # --- SCROLL ---
            if mode == "SCROLL":
                cur_y = (index_tip_pt[1] + middle_tip_pt[1]) // 2
                if scroll_ref_y is None:
                    scroll_ref_y = cur_y
                delta = cur_y - scroll_ref_y
                now = time.time()
                if abs(delta) > SCROLL_MOVE_THRESHOLD and (now - last_scroll_time) > SCROLL_COOLDOWN:
                    going_up = delta < 0
                    if SCROLL_USE_WHEEL:
                        pyautogui.scroll(SCROLL_WHEEL_AMOUNT if going_up else -SCROLL_WHEEL_AMOUNT)
                    if SCROLL_USE_ARROW_KEYS:
                        pyautogui.press(SCROLL_KEY_UP if going_up else SCROLL_KEY_DOWN)
                    label = "SCROLL UP" if going_up else "SCROLL DOWN"
                    cv2.putText(frame, label, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                    last_scroll_time = now
                    scroll_ref_y = cur_y
            else:
                scroll_ref_y = None
 
            # --- PALM OPEN -> CLEAR CANVAS ---
            if mode == "PALM_OPEN":
                now = time.time()
                if palm_open_since is None:
                    palm_open_since = now
                elif now - palm_open_since > PALM_OPEN_HOLD_SECONDS:
                    canvas[:] = 0
                    palm_open_since = now
                    cv2.putText(frame, "CANVAS CLEARED", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
            else:
                palm_open_since = None
 
            # --- FIST -> FALLING STARS ---
            if mode == "FIST":
                for _ in range(STARS_SPAWN_PER_FRAME):
                    if len(stars) < STARS_MAX_ON_SCREEN:
                        stars.append(Star(w))
        else:
            prev_draw_point = None
            last_star_point = None
            scroll_ref_y = None
            palm_open_since = None
 
        # Update + draw stars every frame (they keep falling even after fist opens)
        stars_layer = np.zeros((h, w, 3), dtype=np.uint8)
        alive_stars = []
        for star in stars:
            star.update()
            if star.y < h + 20:
                star.draw(stars_layer)
                alive_stars.append(star)
        stars = alive_stars
 
        combined = cv2.addWeighted(frame, 1.0, canvas, 1.0, 0)
        combined = cv2.addWeighted(combined, 1.0, stars_layer, 1.0, 0)
 
        # HUD
        cv2.rectangle(combined, (0, 0), (w, 70), (30, 30, 30), -1)
        cv2.putText(combined, f"Mode: {mode}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(combined, f"Scroll-only mode: {'ON' if scroll_only_mode else 'OFF'} (space to toggle)",
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        if result.hand_landmarks:
            cv2.putText(combined, debug_text, (w - 260, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        cv2.circle(combined, (w - 30, 30), 10, ink_color, -1)
 
        cv2.imshow("GestureFlow-AI", combined)
 
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            canvas[:] = 0
        elif key == ord("s"):
            filename = f"drawing_{int(time.time())}.png"
            cv2.imwrite(filename, canvas)
            print("Saved", filename)
        elif key in [ord(k) for k in INK_COLORS]:
            ink_color = INK_COLORS[chr(key)]
        elif key in (ord("+"), ord("=")):
            brush_thickness = min(40, brush_thickness + 2)
        elif key == ord("-"):
            brush_thickness = max(2, brush_thickness - 2)
        elif key == ord(" "):
            scroll_only_mode = not scroll_only_mode
 
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Camera closed.")
 
 
if __name__ == "__main__":
    main()
 