"""
Camera diagnostic — run this BEFORE gesture_controller.py.
It has nothing to do with mediapipe or gestures; it only tests whether
OpenCV can open your webcam at all, and prints exactly what's failing.
"""

import cv2
import sys

print("Python:", sys.version)
print("OpenCV:", cv2.__version__)
print("Platform:", sys.platform)
print()

backends_to_try = [("CAP_DSHOW", cv2.CAP_DSHOW), ("CAP_MSMF", cv2.CAP_MSMF), ("CAP_ANY", cv2.CAP_ANY)] \
    if sys.platform.startswith("win") else [("CAP_ANY", cv2.CAP_ANY)]

found_any = False

for index in range(5):
    for name, backend in backends_to_try:
        cap = cv2.VideoCapture(index, backend)
        opened = cap.isOpened()
        frame_ok = False
        if opened:
            ret, frame = cap.read()
            frame_ok = ret and frame is not None
        print(f"Index {index} | backend {name:9s} | isOpened={opened} | frame_read={frame_ok}")
        if frame_ok:
            found_any = True
            h, w = frame.shape[:2]
            print(f"   -> SUCCESS: got a {w}x{h} frame from index {index} using {name}")
            cv2.imshow(f"Test - index {index} - press any key to close", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        cap.release()

print()
if not found_any:
    print("No camera responded on any index/backend.")
    print("This means it's an OS/permission/driver issue, not the gesture script.")
    print("Next steps:")
    print("  1. Open Windows Camera app by itself - does IT show your webcam feed?")
    print("     - If Camera app ALSO fails: your webcam driver/hardware is the problem")
    print("       (device manager, restart, check it's not disabled).")
    print("     - If Camera app WORKS: it's a permissions issue for Python specifically.")
    print("  2. Windows Settings > Privacy & security > Camera:")
    print("     - Turn ON 'Camera access'")
    print("     - Turn ON 'Let apps access your camera'")
    print("     - Scroll down to 'Let desktop apps access your camera' and turn it ON")
    print("       (this one is the most commonly missed setting)")
    print("  3. Close Zoom/Teams/Skype/browser tabs/any other app that might be holding the camera.")
    print("  4. Run this script from a NORMAL (non-administrator) terminal.")
    print("  5. Temporarily disable antivirus webcam protection to test if that's blocking it.")
else:
    print("At least one index/backend worked — note which one and tell me, "
          "I'll pin gesture_controller.py to that exact index/backend.")