"""
Camera and Video Stream wrapper module.
Manages webcam access, frame validation, FPS estimation, and resolution.
"""

import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from core import config

logger = logging.getLogger(__name__)
_CAMERA_THREAD_LOCK = threading.Lock()
_CAMERA_LOCK_PATH = Path(tempfile.gettempdir()) / "attendance_pro_camera.lock"


class Camera:
    """VideoCapture wrapper with an exclusive cross-process camera lock."""

    def __init__(
        self,
        source: int = config.DEFAULT_CAMERA_INDEX,
        width: int = config.DEFAULT_FRAME_WIDTH,
        height: int = config.DEFAULT_FRAME_HEIGHT,
        fps: int = config.DEFAULT_FPS,
    ):
        self.source = source
        self.target_width = width
        self.target_height = height
        self.target_fps = fps
        self.cap: Optional[cv2.VideoCapture] = None
        self.error: Optional[str] = None
        self._first_frame: Optional[np.ndarray] = None
        self.actual_width: Optional[int] = None
        self.actual_height: Optional[int] = None
        self.auto_exposure_enabled = False
        self.auto_white_balance_enabled = False
        self._lock_file = None
        self._thread_lock_owned = False
        self._os_lock_owned = False
        self._prev_time = 0.0
        self._fps = 0.0
        self._fps_alpha = 0.9

    def _acquire_lock(self) -> bool:
        if not _CAMERA_THREAD_LOCK.acquire(blocking=False):
            self.error = "Another Attendance Pro camera session is already running."
            return False
        self._thread_lock_owned = True
        try:
            self._lock_file = open(_CAMERA_LOCK_PATH, "a+b")
            self._lock_file.seek(0)
            if os.name == "nt":
                import msvcrt

                if self._lock_file.read(1) == b"":
                    self._lock_file.seek(0)
                    self._lock_file.write(b"\0")
                    self._lock_file.flush()
                self._lock_file.seek(0)
                msvcrt.locking(self._lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._os_lock_owned = True
        except (ImportError, OSError) as exc:
            self.error = "The webcam is already in use by another application or Attendance Pro session."
            logger.info("Camera lock could not be acquired: %s", exc)
            self._release_lock()
            return False
        return True

    def _release_lock(self):
        lock_file = self._lock_file
        self._lock_file = None
        try:
            if lock_file is not None:
                try:
                    if self._os_lock_owned:
                        if os.name == "nt":
                            import msvcrt

                            lock_file.seek(0)
                            msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
                        else:
                            import fcntl

                            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except OSError as exc:
                    logger.warning("Could not unlock camera lock file: %s", exc)
                finally:
                    self._os_lock_owned = False
                    try:
                        lock_file.close()
                    except OSError as exc:
                        logger.warning("Could not close camera lock file: %s", exc)
        finally:
            if self._thread_lock_owned:
                self._thread_lock_owned = False
                _CAMERA_THREAD_LOCK.release()

    def start(self) -> bool:
        """Opens the webcam and confirms a real frame is available before returning."""
        if self.cap is not None and self.cap.isOpened():
            return True
        if not self._acquire_lock():
            return False

        backends = [cv2.CAP_DSHOW, None] if os.name == "nt" else [None]
        camera_opened = False
        for backend in backends:
            capture = None
            try:
                capture = (
                    cv2.VideoCapture(self.source, backend)
                    if backend is not None
                    else cv2.VideoCapture(self.source)
                )
                if not capture.isOpened():
                    capture.release()
                    continue
                camera_opened = True
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
                capture.set(cv2.CAP_PROP_FPS, self.target_fps)
                self.auto_exposure_enabled = self._enable_camera_control(
                    capture, cv2.CAP_PROP_AUTO_EXPOSURE, 0.75
                )
                self.auto_white_balance_enabled = self._enable_camera_control(
                    capture, cv2.CAP_PROP_AUTO_WB, 1.0
                )

                frame = self._read_start_frame(capture)
                if frame is not None and not self._meets_fallback_resolution(frame):
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FALLBACK_FRAME_WIDTH)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FALLBACK_FRAME_HEIGHT)
                    fallback_frame = self._read_start_frame(capture)
                    if fallback_frame is not None:
                        frame = fallback_frame

                if frame is not None:
                    self.cap = capture
                    self._first_frame = frame
                    self.actual_height, self.actual_width = frame.shape[:2]
                    self._prev_time = time.monotonic()
                    self._fps = 0.0
                    self.error = None
                    return True
                capture.release()
            except cv2.error as exc:
                if capture is not None:
                    capture.release()
                logger.info("Could not initialize camera backend %s: %s", backend, exc)

        if camera_opened:
            self.error = (
                f"Camera {self.source} opened without producing video. Check camera privacy "
                "permissions and close other applications using the webcam."
            )
        else:
            self.error = (
                f"Could not open camera {self.source}. Check camera availability and privacy "
                "permissions, and close other applications using the webcam."
            )
        self._release_lock()
        return False

    @staticmethod
    def _read_start_frame(capture: cv2.VideoCapture) -> Optional[np.ndarray]:
        for _ in range(5):
            success, candidate = capture.read()
            if success and candidate is not None and candidate.size:
                return candidate
            time.sleep(0.05)
        return None

    @staticmethod
    def _enable_camera_control(
        capture: cv2.VideoCapture, property_id: int, value: float
    ) -> bool:
        try:
            current_value = float(capture.get(property_id))
            if np.isfinite(current_value) and abs(current_value - value) < 0.05:
                return True
            if not capture.set(property_id, value):
                return False
            actual_value = float(capture.get(property_id))
        except (AttributeError, cv2.error, TypeError, ValueError):
            return False
        return np.isfinite(actual_value) and abs(actual_value - value) < 0.05

    @staticmethod
    def _meets_fallback_resolution(frame: np.ndarray) -> bool:
        height, width = frame.shape[:2]
        return (
            width >= config.FALLBACK_FRAME_WIDTH
            and height >= config.FALLBACK_FRAME_HEIGHT
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads the validated first frame or a subsequent frame and updates FPS."""
        if self._first_frame is not None:
            frame = self._first_frame
            self._first_frame = None
            success = True
        elif self.cap is None or not self.cap.isOpened():
            return False, None
        else:
            try:
                success, frame = self.cap.read()
            except cv2.error as exc:
                logger.warning("Camera read failed: %s", exc)
                return False, None

        if not success or frame is None or not frame.size:
            return False, None

        now = time.monotonic()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self._fps = self._fps_alpha * self._fps + (1.0 - self._fps_alpha) * instant_fps
        return True, frame

    @property
    def fps(self) -> float:
        return round(self._fps, 1)

    @property
    def resolution(self) -> str:
        if self.actual_width is None or self.actual_height is None:
            return "unknown"
        return f"{self.actual_width}x{self.actual_height}"

    def stop(self):
        """Releases the webcam and its exclusive lock."""
        capture = self.cap
        self.cap = None
        self._first_frame = None
        self.actual_width = None
        self.actual_height = None
        self.auto_exposure_enabled = False
        self.auto_white_balance_enabled = False
        try:
            if capture is not None:
                capture.release()
        finally:
            self._release_lock()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    @staticmethod
    def list_available_cameras(max_tested: int = 4) -> List[int]:
        """Checks camera indexes by acquiring and releasing them one at a time."""
        available = []
        for index in range(max_tested):
            camera = Camera(source=index)
            try:
                if camera.start():
                    available.append(index)
            finally:
                camera.stop()
        return available
