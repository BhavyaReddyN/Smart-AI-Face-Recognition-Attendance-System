"""Tests for the WebRTC frame buffer and camera resolution constraints."""

from fractions import Fraction
import unittest

import av
import cv2
import numpy as np

from core.webrtc_capture import (
    LatestFrameBuffer,
    enhance_camera_preview,
    has_fallback_resolution,
    webcam_constraints,
)


class TestWebRtcCapture(unittest.TestCase):
    def test_callback_enhances_preview_but_keeps_original_full_resolution_frame(self):
        image = np.full((720, 1280, 3), 24, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = 30
        frame.time_base = Fraction(1, 30)
        buffer = LatestFrameBuffer()

        preview = buffer.video_frame_callback(frame)
        self.assertIsNot(preview, frame)
        self.assertEqual(preview.pts, frame.pts)
        self.assertEqual(preview.time_base, frame.time_base)
        preview_image = preview.to_ndarray(format="bgr24")
        self.assertEqual(preview_image.shape, image.shape)
        self.assertFalse(np.array_equal(preview_image, image))

        captured = buffer.capture()
        self.assertIsNotNone(captured)
        self.assertEqual(captured.shape, image.shape)
        np.testing.assert_array_equal(captured, image)

        captured[0, 0] = 0
        self.assertFalse(np.array_equal(buffer.capture()[0, 0], captured[0, 0]))

    def test_preview_enhancement_does_not_modify_source(self):
        image = np.full((180, 240, 3), 36, dtype=np.uint8)
        original = image.copy()

        preview = enhance_camera_preview(image)

        self.assertEqual(preview.shape, image.shape)
        self.assertEqual(preview.dtype, image.dtype)
        self.assertFalse(np.array_equal(preview, image))
        source_luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).mean()
        preview_luminance = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY).mean()
        self.assertGreater(preview_luminance, source_luminance)
        np.testing.assert_array_equal(image, original)

    def test_preview_sharpening_improves_soft_edges(self):
        image = np.zeros((160, 160, 3), dtype=np.uint8)
        image[:, 80:] = 100
        soft_image = cv2.GaussianBlur(image, (21, 21), 0)
        original = soft_image.copy()

        preview = enhance_camera_preview(soft_image)

        source_gray = cv2.cvtColor(soft_image, cv2.COLOR_BGR2GRAY)
        preview_gray = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
        source_sharpness = cv2.Laplacian(source_gray, cv2.CV_64F).var()
        preview_sharpness = cv2.Laplacian(preview_gray, cv2.CV_64F).var()
        self.assertGreater(preview_sharpness, source_sharpness)
        np.testing.assert_array_equal(soft_image, original)

    def test_capture_is_cleared_when_stream_stops(self):
        buffer = LatestFrameBuffer()
        frame = av.VideoFrame.from_ndarray(
            np.ones((720, 1280, 3), dtype=np.uint8), format="bgr24"
        )
        buffer.video_frame_callback(frame)

        buffer.clear()

        self.assertIsNone(buffer.capture())

    def test_constraints_prefer_full_hd_and_require_720p_fallback(self):
        constraints = webcam_constraints()
        self.assertEqual(constraints["video"]["width"], {"ideal": 1920, "min": 1280})
        self.assertEqual(constraints["video"]["height"], {"ideal": 1080, "min": 720})
        self.assertFalse(constraints["audio"])

    def test_actual_frame_dimensions_are_checked_without_upscaling(self):
        self.assertTrue(has_fallback_resolution(np.zeros((720, 1280, 3), dtype=np.uint8)))
        self.assertFalse(has_fallback_resolution(np.zeros((480, 640, 3), dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
