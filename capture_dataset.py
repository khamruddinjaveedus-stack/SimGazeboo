"""Capture gesture dataset for the Sim Golazo CNN.

Runs through 5 gestures in sequence. For each one:
  * Shows a 3-second countdown so you can get into position
  * Captures 60 frames (~5 seconds at 12 fps)
  * Saves them to dataset/gesture_dataset/<class>/

Press 's' to skip the current gesture, 'q' to quit early.

Tip for good data:
  * Vary your hand position (move it around the frame)
  * Vary distance (closer/farther from camera)
  * Slightly rotate your hand
  * Keep the same lighting you'll demo in
"""

import os
import sys
import time
from pathlib import Path

import cv2

# Order matters — must match the alphabetical order TensorFlow uses when
# reading class folders. We deliberately give them sortable names.
GESTURES = [
    ("01_closed_fist",      "Closed fist (DEFEND)",
     "Make a fist. Knuckles toward camera."),
    ("02_open_palm",        "Open palm (PASS)",
     "Open hand, fingers spread, palm toward camera."),
    ("03_point_left",       "Point left (MOVE_LEFT)",
     "Index finger pointing left, other fingers folded."),
    ("04_point_right",      "Point right (MOVE_RIGHT)",
     "Index finger pointing right, other fingers folded."),
    ("05_thumb_up",         "Thumb up (SHOOT)",
     "Thumb pointing up, fist closed."),
]

FRAMES_PER_GESTURE = 60
COUNTDOWN_SECONDS = 3
OUTPUT_DIR = Path("dataset/gesture_dataset")


def capture_one(cap, name: str, label: str, instruction: str) -> int:
    """Capture FRAMES_PER_GESTURE images for a single gesture. Returns count."""
    out_dir = OUTPUT_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Countdown
    countdown_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        elapsed = time.time() - countdown_start
        remaining = COUNTDOWN_SECONDS - int(elapsed)
        if remaining <= 0:
            break
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
        cv2.putText(frame, label, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 220, 255), 2)
        cv2.putText(frame, instruction, (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Get ready... {remaining}",
                    (frame.shape[1] // 2 - 130, frame.shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (60, 220, 90), 3)
        cv2.imshow("Sim Golazo dataset capture", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return -1

    # Capture
    saved = 0
    while saved < FRAMES_PER_GESTURE:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)

        # Save the *clean* frame, then draw overlay for display only
        save_path = out_dir / f"{int(time.time() * 1000)}_{saved:03d}.jpg"
        cv2.imwrite(str(save_path), frame)
        saved += 1

        # Display
        display = frame.copy()
        cv2.rectangle(display, (0, 0), (display.shape[1], 80), (0, 80, 0), -1)
        cv2.putText(display, f"Recording: {label}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, f"{saved}/{FRAMES_PER_GESTURE} frames captured",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)
        # Progress bar
        bw = display.shape[1] - 40
        pw = int(bw * saved / FRAMES_PER_GESTURE)
        cv2.rectangle(display, (20, display.shape[0] - 30),
                      (20 + bw, display.shape[0] - 10), (60, 60, 60), -1)
        cv2.rectangle(display, (20, display.shape[0] - 30),
                      (20 + pw, display.shape[0] - 10), (60, 220, 90), -1)
        cv2.putText(display, "Move your hand around for variety",
                    (24, display.shape[0] - 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

        cv2.imshow("Sim Golazo dataset capture", display)
        key = cv2.waitKey(50) & 0xFF      # ~20 fps
        if key == ord("q"):
            return -1
        if key == ord("s"):
            print(f"  Skipped {name} after {saved} frames")
            return saved
    return saved


def main() -> int:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam not available.")
        return 1
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Sim Golazo gesture dataset capture")
    print("=" * 60)
    print(f"Capturing {FRAMES_PER_GESTURE} frames for each of "
          f"{len(GESTURES)} gestures.")
    print("During capture, MOVE YOUR HAND around (different positions, slight")
    print("rotations, vary distance) so the model generalises well.")
    print("Press 's' to skip the current gesture, 'q' to quit early.")
    print("=" * 60)
    input("Press Enter when ready...")

    total = 0
    for name, label, instruction in GESTURES:
        print(f"\n>>> Capturing: {label}")
        print(f"    {instruction}")
        n = capture_one(cap, name, label, instruction)
        if n == -1:
            print("Aborted.")
            break
        total += n
        print(f"    Saved {n} frames to {OUTPUT_DIR / name}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Total frames captured: {total}")
    print(f"Dataset saved at: {OUTPUT_DIR.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
