import unittest

import numpy as np

from core.anti_spoofing import AntiSpoofingDetector
from core.detector import DetectedFace


class TestAntiSpoofing(unittest.TestCase):
    def test_motion_history_is_face_specific_and_requires_multiple_frames(self):
        detector = AntiSpoofingDetector(
            min_sharpness=0.0,
            min_motion_variance=0.1,
            minimum_frames=3,
        )
        crop = np.random.default_rng(1).integers(0, 256, (80, 80, 3), dtype=np.uint8)
        landmarks = np.array(
            [[20, 25], [55, 25], [38, 42], [25, 60], [52, 60]],
            dtype=np.float32,
        )
        face = DetectedFace((0, 0, 80, 80), landmarks, 0.99, np.zeros(15, dtype=np.float32))

        first = detector.check_liveness(crop, face, track_id=1)
        second = detector.check_liveness(crop, face, track_id=1)
        self.assertFalse(first.is_live)
        self.assertIn("1/3", first.reason)
        self.assertIn("2/3", second.reason)

        moved_landmarks = landmarks + np.array([3.0, 0.0], dtype=np.float32)
        moved_face = DetectedFace((0, 0, 80, 80), moved_landmarks, 0.99, face.raw_face)
        third = detector.check_liveness(crop, moved_face, track_id=1)
        self.assertTrue(third.is_live)

        other_face = detector.check_liveness(crop, face, track_id=2)
        self.assertFalse(other_face.is_live)
        self.assertIn("1/3", other_face.reason)


if __name__ == "__main__":
    unittest.main()
