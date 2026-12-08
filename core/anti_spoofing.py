"""
Anti-Spoofing and Liveness Verification module.
Protects the attendance system against presentation attacks (printed photos, phone screen replays).
Uses Laplacian texture sharpness and landmark micro-motion dynamics across frames.
"""

from collections import deque
from dataclasses import dataclass
import time
from typing import Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np

from core.detector import DetectedFace


@dataclass
class LivenessResult:
    """Represents the liveness verification outcome."""
    is_live: bool
    confidence: float  # [0.0, 100.0]
    reason: str
    sharpness_score: float
    motion_score: float


class AntiSpoofingDetector:
    """
    Lightweight, real-time passive liveness detector.
    Analyzes:
    1. High-frequency texture sharpness (detects printed paper blur or screen pixelation).
    2. Landmark micro-motion variance over a sliding temporal window (detects static photos).
    """

    def __init__(
        self,
        history_length: int = 10,
        min_sharpness: float = 40.0,
        min_motion_variance: float = 0.80,
        minimum_frames: int = 3,
    ):
        self.history_length = history_length
        self.min_sharpness = min_sharpness
        self.min_motion_variance = min_motion_variance
        self.minimum_frames = minimum_frames

        self._landmark_history: Dict[int, Deque[np.ndarray]] = {}
        self._track_boxes: Dict[int, Tuple[int, int, int, int]] = {}
        self._track_last_seen: Dict[int, float] = {}
        self._next_track_id = 1

    def assign_track_ids(self, faces: List[DetectedFace], stale_seconds: float = 2.0) -> List[int]:
        """Associate detections across frames using face-box overlap and center distance."""
        now = time.monotonic()
        stale = [track for track, seen in self._track_last_seen.items() if now - seen > stale_seconds]
        for track in stale:
            self._track_last_seen.pop(track, None)
            self._track_boxes.pop(track, None)
            self._landmark_history.pop(track, None)

        available = set(self._track_boxes)
        assigned = []
        for face in faces:
            x, y, width, height = face.box
            best_track = None
            best_score = 0.0
            for track in available:
                tx, ty, tw, th = self._track_boxes[track]
                ix1, iy1 = max(x, tx), max(y, ty)
                ix2, iy2 = min(x + width, tx + tw), min(y + height, ty + th)
                intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = width * height + tw * th - intersection
                iou = intersection / union if union else 0.0
                center_distance = np.hypot((x + width / 2) - (tx + tw / 2), (y + height / 2) - (ty + th / 2))
                max_distance = max(width, height, tw, th) * 1.5
                score = max(iou, 0.2 if center_distance <= max_distance else 0.0)
                if score > best_score:
                    best_track, best_score = track, score

            if best_track is None:
                best_track = self._next_track_id
                self._next_track_id += 1
            else:
                available.remove(best_track)
            self._track_boxes[best_track] = face.box
            self._track_last_seen[best_track] = now
            assigned.append(best_track)
        return assigned

    def compute_texture_sharpness(self, face_crop: np.ndarray) -> float:
        """
        Computes the Laplacian variance of the face crop.
        Low values (<40) indicate out-of-focus prints or low-res display replays.
        """
        if face_crop is None or face_crop.size == 0:
            return 0.0

        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY) if len(face_crop.shape) == 3 else face_crop
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        variance = float(laplacian.var())
        return variance

    def compute_motion_variance(self, current_landmarks: np.ndarray, track_id: int = 0) -> float:
        """
        Tracks micro-movements of facial landmarks across recent frames.
        Natural human faces exhibit involuntary saccades and breathing micro-shifts (variance > 0.8).
        A static printed photo held in hand has near-zero relative landmark variation.
        """
        history = self._landmark_history.setdefault(
            track_id, deque(maxlen=self.history_length)
        )
        history.append(current_landmarks.copy())

        if len(history) < self.minimum_frames:
            return 0.0

        history_array = np.array(list(history))
        # Compute standard deviation of landmarks across time window
        std_per_point = np.std(history_array, axis=0)  # Shape: (5, 2)
        mean_motion = float(np.mean(std_per_point))
        return mean_motion

    def reset_history(self):
        """Clears sliding motion window."""
        self._landmark_history.clear()
        self._track_boxes.clear()
        self._track_last_seen.clear()

    def check_liveness(
        self, face_crop: np.ndarray, face: DetectedFace, track_id: int = 0
    ) -> LivenessResult:
        """
        Evaluates face liveness based on texture sharpness and landmark dynamics.
        """
        sharpness = self.compute_texture_sharpness(face_crop)
        x, y, width, height = face.box
        normalized_landmarks = face.landmarks.copy()
        normalized_landmarks[:, 0] = (normalized_landmarks[:, 0] - x) / max(width, 1) * 100.0
        normalized_landmarks[:, 1] = (normalized_landmarks[:, 1] - y) / max(height, 1) * 100.0
        motion = self.compute_motion_variance(normalized_landmarks, track_id=track_id)
        frame_count = len(self._landmark_history[track_id])

        # Check conditions
        sharpness_ok = sharpness >= self.min_sharpness
        enough_frames = frame_count >= self.minimum_frames
        motion_ok = enough_frames and motion >= self.min_motion_variance

        is_live = sharpness_ok and motion_ok
        confidence = 0.0
        reason = "Live Subject"

        if not enough_frames:
            is_live = False
            reason = f"Collecting face motion evidence ({frame_count}/{self.minimum_frames} frames)"
            confidence = 0.0
        elif not sharpness_ok:
            is_live = False
            reason = f"Texture blur / screen replay detected (score: {sharpness:.1f} < {self.min_sharpness})"
            confidence = max(10.0, (sharpness / self.min_sharpness) * 40.0)
        elif not motion_ok:
            is_live = False
            reason = f"Static photo spoof detected (motion: {motion:.2f} < {self.min_motion_variance})"
            confidence = max(10.0, (motion / self.min_motion_variance) * 40.0)
        else:
            is_live = True
            # Compute confidence score
            s_factor = min(1.0, sharpness / 100.0)
            m_factor = min(1.0, motion / 2.0)
            confidence = float(min(100.0, 60.0 + (s_factor * 20.0) + (m_factor * 20.0)))

        return LivenessResult(
            is_live=is_live,
            confidence=round(confidence, 1),
            reason=reason,
            sharpness_score=round(sharpness, 1),
            motion_score=round(motion, 2),
        )
