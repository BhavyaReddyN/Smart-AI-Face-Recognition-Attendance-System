"""Tests for webcam startup validation and exclusive access."""

import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from core.camera import Camera


class FakeCapture:
    def __init__(self, opened=True, frames=None):
        self.opened = opened
        self.frames = list(frames or [])
        self.release_count = 0
        self.set_calls = []
        self.properties = {}

    def isOpened(self):
        return self.opened

    def set(self, _property, _value):
        self.set_calls.append((_property, _value))
        self.properties[_property] = _value
        return True

    def get(self, property_id):
        return self.properties.get(property_id, -1.0)

    def read(self):
        if self.frames:
            return self.frames.pop(0)
        return False, None

    def release(self):
        self.release_count += 1
        self.opened = False


class TestCamera(unittest.TestCase):
    def test_start_requires_a_real_frame_and_stop_releases_capture(self):
        frame = np.ones((32, 48, 3), dtype=np.uint8)
        capture = FakeCapture(frames=[(True, frame), (True, frame)])
        camera = Camera()

        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            self.assertTrue(camera.start())
            success, first_frame = camera.read()
            self.assertTrue(success)
            self.assertIs(first_frame, frame)
            camera.stop()

        self.assertEqual(capture.release_count, 1)
        self.assertIsNone(camera.cap)

    def test_requests_full_hd_then_falls_back_to_actual_720p(self):
        low_frame = np.ones((480, 640, 3), dtype=np.uint8)
        fallback_frame = np.ones((720, 1280, 3), dtype=np.uint8)
        capture = FakeCapture(
            frames=[(True, low_frame), (True, fallback_frame)]
        )
        camera = Camera()

        with patch("core.camera.cv2.VideoCapture", return_value=capture):
            self.assertTrue(camera.start())
            self.assertEqual(camera.resolution, "1280x720")
            success, first_frame = camera.read()
            self.assertTrue(success)
            self.assertIs(first_frame, fallback_frame)
            camera.stop()

        width_requests = [
            value
            for property_id, value in capture.set_calls
            if property_id == cv2.CAP_PROP_FRAME_WIDTH
        ]
        height_requests = [
            value
            for property_id, value in capture.set_calls
            if property_id == cv2.CAP_PROP_FRAME_HEIGHT
        ]
        self.assertEqual(width_requests[:2], [1920, 1280])
        self.assertEqual(height_requests[:2], [1080, 720])

    def test_failed_camera_open_reports_error_and_releases_lock(self):
        captures = [FakeCapture(opened=False) for _ in range(2 if os.name == "nt" else 1)]
        camera = Camera()

        with patch("core.camera.cv2.VideoCapture", side_effect=captures):
            self.assertFalse(camera.start())

        self.assertIn("open camera 0", camera.error)
        self.assertTrue(all(capture.release_count for capture in captures))
        self.assertTrue(camera._acquire_lock())
        camera._release_lock()

    def test_open_camera_without_frames_is_released(self):
        captures = [FakeCapture() for _ in range(2 if os.name == "nt" else 1)]
        camera = Camera()

        with patch("core.camera.cv2.VideoCapture", side_effect=captures):
            self.assertFalse(camera.start())

        self.assertTrue(all(capture.release_count for capture in captures))
        self.assertIn("without producing video", camera.error)

    def test_second_camera_session_is_rejected(self):
        frame = np.ones((32, 48, 3), dtype=np.uint8)
        capture = FakeCapture(frames=[(True, frame)])
        first_camera = Camera()
        second_camera = Camera()

        with patch("core.camera.cv2.VideoCapture", return_value=capture) as open_camera:
            self.assertTrue(first_camera.start())
            self.assertFalse(second_camera.start())
            self.assertIn("already running", second_camera.error)
            self.assertEqual(open_camera.call_count, 1)
            first_camera.stop()
