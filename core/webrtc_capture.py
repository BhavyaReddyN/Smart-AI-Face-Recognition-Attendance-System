"""Thread-safe access to the latest unmodified WebRTC camera frame."""

from threading import Lock
from typing import Optional

import av
import cv2
import numpy as np


def enhance_camera_preview(image: np.ndarray) -> np.ndarray:
    """Improve preview visibility without changing the saved camera frame."""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A non-empty three-channel camera frame is required.")

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    mean_luminance = float(np.mean(luminance))
    if mean_luminance < 100:
        offset = min(36.0, (100.0 - mean_luminance) * 0.45)
        luminance = cv2.convertScaleAbs(luminance, alpha=1.0, beta=offset)

    luminance = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(
        luminance
    )
    enhanced = cv2.cvtColor(
        cv2.merge((luminance, channel_a, channel_b)), cv2.COLOR_LAB2BGR
    )
    softened = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=0.8)
    return cv2.addWeighted(enhanced, 1.15, softened, -0.15, 0)


class LatestFrameBuffer:
    """Keeps a copy of the newest decoded camera frame for Streamlit actions."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._frame: Optional[np.ndarray] = None

    def video_frame_callback(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")
        with self._lock:
            self._frame = image.copy()

        preview = av.VideoFrame.from_ndarray(
            enhance_camera_preview(image), format="bgr24"
        )
        preview.pts = frame.pts
        if frame.time_base is not None:
            preview.time_base = frame.time_base
        return preview

    def capture(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def clear(self) -> None:
        with self._lock:
            self._frame = None


def webcam_constraints() -> dict:
    """Prefer 1080p while requiring the requested 720p fallback at minimum."""
    return {
        "audio": False,
        "video": {
            "width": {"ideal": 1920, "min": 1280},
            "height": {"ideal": 1080, "min": 720},
            "frameRate": {"ideal": 30},
        },
    }


def has_fallback_resolution(image: np.ndarray) -> bool:
    height, width = image.shape[:2]
    return width >= 1280 and height >= 720
