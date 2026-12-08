"""Heuristic checks for face-image visibility before student enrollment."""

from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np


MINIMUM_FACE_SIZE = 80


@dataclass(frozen=True)
class ImageQualityReport:
    width: int
    height: int
    brightness: float
    contrast: float
    sharpness: float
    issues: Tuple[str, ...]

    @property
    def acceptable(self) -> bool:
        return not self.issues


def assess_face_image(image: np.ndarray) -> ImageQualityReport:
    """Measure a face crop without modifying or upscaling the source image."""
    if image is None or image.size == 0 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("A non-empty three-channel face image is required.")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    if max(width, height) > 112:
        scale = 112.0 / max(width, height)
        sharpness_gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sharpness_gray = gray

    sharpness = float(cv2.Laplacian(sharpness_gray, cv2.CV_64F).var())
    issues = []

    if min(width, height) < MINIMUM_FACE_SIZE:
        issues.append("face is too small; move closer to the camera")
    if brightness < 45:
        issues.append("face is too dark; add light in front of the face")
    elif brightness > 220:
        issues.append("face is overexposed; reduce direct light")
    if contrast < 18:
        issues.append("face has very low contrast; improve the lighting")
    if sharpness < 25:
        issues.append("face is blurry; hold still and refocus")

    return ImageQualityReport(
        width=width,
        height=height,
        brightness=brightness,
        contrast=contrast,
        sharpness=sharpness,
        issues=tuple(issues),
    )


def face_box_is_large_enough(box: Tuple[int, int, int, int]) -> bool:
    return box[2] >= MINIMUM_FACE_SIZE and box[3] >= MINIMUM_FACE_SIZE


def face_is_centered(
    box: Tuple[int, int, int, int], image_shape: Tuple[int, ...]
) -> bool:
    """Require the detected face center to remain inside the central 60% area."""
    height, width = image_shape[:2]
    if width <= 0 or height <= 0:
        return False
    x, y, face_width, face_height = box
    center_x = (x + face_width / 2) / width
    center_y = (y + face_height / 2) / height
    return 0.2 <= center_x <= 0.8 and 0.2 <= center_y <= 0.8
