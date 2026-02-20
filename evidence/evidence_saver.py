import cv2
import os
from datetime import datetime
import time

# Cooldown to avoid saving too many images (in seconds)
SAVE_COOLDOWN = 5

_last_saved_time = 0


def save_evidence(frame, safety_percentage):
    """
    Saves evidence image ONLY for live camera when safety < 100%
    """

    global _last_saved_time

    # ✅ Save only if violation exists
    if safety_percentage >= 100:
        return None

    current_time = time.time()

    # ✅ Cooldown check
    if current_time - _last_saved_time < SAVE_COOLDOWN:
        return None

    _last_saved_time = current_time

    # Evidence folder
    folder = "evidence/images"
    os.makedirs(folder, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"violation_{safety_percentage}pct_{timestamp}.jpg"
    path = os.path.join(folder, filename)

    # Save frame
    cv2.imwrite(path, frame)

    return path
