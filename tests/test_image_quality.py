"""Tests for enrollment image-quality checks."""

import unittest

import cv2
import numpy as np

from core.image_quality import (
    assess_face_image,
    face_box_is_large_enough,
    face_is_centered,
)


class TestImageQuality(unittest.TestCase):
    def test_rejects_dark_and_blurry_face_crops(self):
        dark = np.full((160, 140, 3), 24, dtype=np.uint8)
        report = assess_face_image(dark)
        self.assertFalse(report.acceptable)
        self.assertTrue(any("dark" in issue for issue in report.issues))
        self.assertTrue(any("blurry" in issue for issue in report.issues))

    def test_sharp_well_lit_crop_passes_heuristics(self):
        pattern = np.indices((160, 160)).sum(axis=0) % 2
        image = np.repeat((pattern * 180 + 40).astype(np.uint8)[:, :, None], 3, axis=2)
        report = assess_face_image(image)
        self.assertTrue(report.acceptable, report.issues)
        self.assertEqual((report.width, report.height), (160, 160))

    def test_blur_is_detected_without_modifying_input(self):
        rng = np.random.default_rng(42)
        image = rng.integers(30, 220, size=(160, 160, 3), dtype=np.uint8)
        original = image.copy()
        blurred = cv2.GaussianBlur(image, (21, 21), 0)
        self.assertTrue(any("blurry" in issue for issue in assess_face_image(blurred).issues))
        np.testing.assert_array_equal(image, original)

    def test_face_position_and_size_requirements(self):
        self.assertTrue(face_box_is_large_enough((10, 10, 100, 100)))
        self.assertFalse(face_box_is_large_enough((10, 10, 70, 100)))
        self.assertTrue(face_is_centered((400, 180, 200, 220), (720, 1280, 3)))
        self.assertFalse(face_is_centered((10, 180, 100, 100), (720, 1280, 3)))


if __name__ == "__main__":
    unittest.main()
