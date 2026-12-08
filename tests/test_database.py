"""
Unit tests for Database module.
"""

from pathlib import Path
import sqlite3
import tempfile
import unittest
import numpy as np
from core.database import Database


class TestDatabase(unittest.TestCase):
    def test_legacy_user_assignment_is_atomic_and_one_way(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(Path(tmpdir) / "legacy_assignment.db")
            db.add_faculty(
                faculty_id="FAC-1",
                name="Faculty One",
                phone_number="9888888881",
                department="CS",
                subject_name="Algorithms",
                subject_code="CSE101",
            )
            db.add_user("LEGACY", "Legacy Student", "CS", np.ones(128, dtype=np.float32))
            db.log_attendance(
                user_id="LEGACY",
                name="Legacy Student",
                department="CS",
                status="Present",
                confidence=90.0,
                metric="cosine",
                subject="Algorithms",
                period="Period 1",
            )

            self.assertEqual(len(db.get_unassigned_users()), 1)
            self.assertTrue(db.assign_user_to_faculty("LEGACY", "FAC-1"))
            self.assertFalse(db.get_unassigned_users())
            self.assertEqual(db.get_user("LEGACY")["faculty_id"], "FAC-1")
            self.assertEqual(db.get_attendance_records(faculty_id="FAC-1")[0]["user_id"], "LEGACY")
            self.assertFalse(db.assign_user_to_faculty("LEGACY", "OTHER"))

    def test_faculty_scoped_rosters_and_duplicate_enrollment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = Database(Path(tmpdir) / "faculty_rosters.db")
            for faculty_id, phone in (("FAC-1", "9888888881"), ("FAC-2", "9888888882")):
                db.add_faculty(faculty_id, faculty_id, phone, "CS", "Course", "C101")
            original = np.ones(128, dtype=np.float32)
            db.add_user("SAME-ID", "Owner One Student", "CSE", original, faculty_id="FAC-1")
            db.add_user("OTHER-ID", "Owner Two Student", "IT", original, faculty_id="FAC-2")

            with self.assertRaises(sqlite3.IntegrityError):
                db.add_user("same-id", "Changed Name", "IT", np.zeros(128, dtype=np.float32), faculty_id="FAC-1")

            self.assertEqual(db.get_user("SAME-ID")["name"], "Owner One Student")
            self.assertEqual([u["user_id"] for u in db.get_all_users("FAC-1")], ["SAME-ID"])
            self.assertEqual(set(db.get_gallery(faculty_id="FAC-1")), {"SAME-ID"})
            self.assertTrue(db.update_user_photo("SAME-ID", "updated.jpg", "FAC-1"))
            self.assertEqual(db.get_user("SAME-ID", "FAC-1")["photo_path"], "updated.jpg")
            self.assertEqual(db.get_gallery(faculty_id="FAC-1")["SAME-ID"]["photo_path"], "updated.jpg")
            self.assertFalse(db.update_user_photo("OTHER-ID", "unauthorized.jpg", "FAC-1"))
            self.assertFalse(db.delete_user("OTHER-ID", faculty_id="FAC-1"))
            self.assertTrue(db.delete_user("SAME-ID", faculty_id="FAC-1"))

    def test_database_crud(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_attendance.db"
            db = Database(db_path=db_path)

            # Enrolled identity
            vec = np.random.randn(128).astype(np.float32)
            vec /= np.linalg.norm(vec)

            ok = db.add_user(
                user_id="STU101",
                name="John Student",
                department="Computer Science",
                email="john@university.edu",
                embedding=vec,
                photo_path="data/faces/STU101.jpg",
            )
            self.assertTrue(ok)

            # Fetch user
            user = db.get_user("STU101")
            self.assertIsNotNone(user)
            self.assertEqual(user["name"], "John Student")
            self.assertEqual(user["department"], "Computer Science")
            self.assertTrue(np.allclose(user["embedding"], vec))

            # Test gallery caching
            gallery = db.get_gallery()
            self.assertIn("STU101", gallery)
            self.assertEqual(gallery["STU101"]["name"], "John Student")

            # Test attendance log
            rec_id = db.log_attendance(
                user_id="STU101",
                name="John Student",
                department="Computer Science",
                status="Present",
                confidence=95.5,
                metric="cosine",
            )
            self.assertGreater(rec_id, 0)

            # Query attendance
            records = db.get_attendance_records(user_id="STU101")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["status"], "Present")

            # Check last attendance
            last = db.get_last_attendance("STU101")
            self.assertIsNotNone(last)
            self.assertEqual(last["id"], rec_id)

            # Delete user
            deleted = db.delete_user("STU101")
            self.assertTrue(deleted)
            self.assertIsNone(db.get_user("STU101"))
            self.assertNotIn("STU101", db.get_gallery())


if __name__ == "__main__":
    unittest.main()
