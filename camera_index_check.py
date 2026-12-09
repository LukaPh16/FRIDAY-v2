import glob
import os

import cv2

# Permanent names. The /dev/videoN they point to can change after a
# reboot or USB reconnect; the by-id name doesn't. Put the webcam's
# "-video-index0" entry in CAMERA_DEVICE in config.py.
for folder in ("/dev/v4l/by-id", "/dev/v4l/by-path"):

    print(f"{folder}:")

    entries = sorted(glob.glob(os.path.join(folder, "*")))

    if not entries:
        print("  (none)")

    for path in entries:

        note = ""

        if path.endswith("-video-index0"):
            note = "  <- capture node"
        elif "-video-index" in path:
            note = "  (metadata, can't capture)"

        print(
            f"  {os.path.basename(path)} -> "
            f"{os.path.realpath(path)}{note}"
        )

    print()

for i in range(10):
    cap = cv2.VideoCapture(i)

    if cap.isOpened():
        print(f"Camera index {i}: FOUND")
        ret, frame = cap.read()
        print(f"  Frame available: {ret}")
    else:
        print(f"Camera index {i}: not available")

    cap.release()
