"""
Faculty Authentication and Access Control Manager.
Provides secure Staff ID / Username and Password authentication,
salted PBKDF2-HMAC-SHA256 password hashing, and subject profile management.
"""

import hashlib
import logging
import re
import secrets
import sqlite3
from typing import Optional, Tuple

from core.database import Database

logger = logging.getLogger(__name__)
PASSWORD_ITERATIONS = 310000
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 128


def hash_password(
    password: str, salt: Optional[str] = None, iterations: int = PASSWORD_ITERATIONS
) -> Tuple[str, str]:
    """
    Cryptographically hashes a plaintext password using PBKDF2-HMAC-SHA256
    with a 16-byte random salt and a versioned iteration count.
    Returns (hex_hash, salt_hex).
    """
    if not salt:
        salt = secrets.token_hex(16)
    pwd_bytes = password.encode("utf-8")
    salt_bytes = salt.encode("utf-8")
    pwd_hash = hashlib.pbkdf2_hmac("sha256", pwd_bytes, salt_bytes, iterations).hex()
    return pwd_hash, salt


def verify_password(
    password: str, pwd_hash: str, salt: str, iterations: int = PASSWORD_ITERATIONS
) -> bool:
    """
    Verifies a plaintext password against the stored hash and salt
    using constant-time comparison to prevent timing attacks.
    """
    if not pwd_hash or not salt:
        return False
    calc_hash, _ = hash_password(password, salt, iterations)
    return secrets.compare_digest(calc_hash, pwd_hash)


def password_policy_error(password: str) -> Optional[str]:
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"Password cannot exceed {MAX_PASSWORD_LENGTH} characters."
    if not any(char.isalpha() for char in password) or not any(char.isdigit() for char in password):
        return "Password must include at least one letter and one number."
    return None


class AuthManager:
    """
    Manages Faculty / Staff ID and Password authentication, registration,
    and profile access control.
    """

    def __init__(self, db: Database):
        self.db = db

    @staticmethod
    def public_profile(faculty: Optional[dict]) -> Optional[dict]:
        if faculty is None:
            return None
        return {
            key: value
            for key, value in faculty.items()
            if key not in {"password_hash", "password_salt", "password_iterations"}
        }

    @staticmethod
    def clean_phone(phone: str) -> str:
        """Extracts 10 digits from mobile number string."""
        digits = re.sub(r"\D", "", str(phone))
        if len(digits) > 10:
            return digits[-10:]
        return digits

    def login(self, login_identifier: str, password: str) -> Tuple[bool, Optional[dict], str]:
        """
        Authenticates a faculty member using their Staff/User ID or Mobile Number
        and their created password.
        Returns:
            (success: bool, faculty_profile: Optional[dict], message: str)
        """
        ident = str(login_identifier).strip()
        pwd = str(password)

        if not ident or not pwd:
            return False, None, "Please enter both your Staff ID and password."

        # Look up by Staff ID or Phone
        faculty = self.db.get_faculty_by_id(ident)
        if not faculty:
            # Constant-time dummy computation to mitigate user enumeration timing
            hash_password("dummy_password_timing_protection")
            return False, None, "Invalid username or password. Please verify your Staff ID and password."

        stored_hash = faculty.get("password_hash") or ""
        stored_salt = faculty.get("password_salt") or ""

        if not stored_hash or not stored_salt:
            return False, None, "This account needs a password reset before sign-in. Contact the system administrator."

        # Verify password
        iterations = int(faculty.get("password_iterations") or 100000)
        if not verify_password(pwd, stored_hash, stored_salt, iterations):
            return False, None, "Invalid username or password. Please verify your Staff ID and password."

        if iterations < PASSWORD_ITERATIONS:
            upgraded_hash, upgraded_salt = hash_password(pwd)
            self.db.update_faculty_password(faculty["faculty_id"], upgraded_hash, upgraded_salt)
            faculty = self.db.get_faculty_by_id(faculty["faculty_id"])
        return True, self.public_profile(faculty), f"Welcome back, {faculty['name']}!"

    def register_faculty(
        self,
        faculty_id: str,
        name: str,
        phone_number: str,
        department: str,
        subject_name: str,
        subject_code: str,
        password: str,
    ) -> Tuple[bool, Optional[dict], str]:
        """
        Registers a new faculty profile with Staff ID, assigned subject, and secure password.
        """
        fid = str(faculty_id).strip()
        fname = str(name).strip()
        phone = self.clean_phone(phone_number)
        dept = str(department).strip()
        subj = str(subject_name).strip()
        code = str(subject_code).strip() or "N/A"
        pwd = str(password)

        if not fid or not fname or not subj or not pwd:
            return False, None, "Please fill in all mandatory fields (Staff ID, Name, Subject, and Password)."

        if len(phone) != 10:
            return False, None, "Please enter a valid 10-digit mobile number."

        policy_error = password_policy_error(pwd)
        if policy_error:
            return False, None, policy_error

        # Check if Staff ID is already registered
        existing = self.db.get_faculty_by_id(fid)
        if existing and existing["faculty_id"].lower() == fid.lower():
            return False, None, f"Staff ID '{fid}' is already registered. Please sign in or use another Staff ID."
        if self.db.get_faculty_by_phone(phone):
            return False, None, "This mobile number is already registered to another faculty account."

        # Hash password
        pwd_hash, salt = hash_password(pwd)

        # Save into SQLite database
        try:
            self.db.add_faculty(
                faculty_id=fid,
                name=fname,
                phone_number=phone,
                department=dept,
                subject_name=subj,
                subject_code=code,
                password_hash=pwd_hash,
                password_salt=salt,
                password_iterations=PASSWORD_ITERATIONS,
            )
        except sqlite3.IntegrityError:
            logger.info("Rejected duplicate faculty registration for ID %s", fid)
            return False, None, "Staff ID or mobile number is already registered."
        except sqlite3.Error:
            logger.exception("Database error registering faculty ID %s", fid)
            return False, None, "Registration could not be completed because of a database error."

        created = self.public_profile(self.db.get_faculty_by_id(fid))
        logger.info(f"Registered new faculty: {fname} (ID: {fid}, Subject: {subj})")
        return True, created, f"Account successfully created for {fname} ({subj})!"

    def change_password(self, faculty_id: str, old_password: str, new_password: str) -> Tuple[bool, str]:
        """Allows an authenticated faculty to update their password."""
        fid = str(faculty_id).strip()
        old_pwd = str(old_password)
        new_pwd = str(new_password)

        if not fid or not old_pwd or not new_pwd:
            return False, "Please fill in both old and new passwords."

        policy_error = password_policy_error(new_pwd)
        if policy_error:
            return False, policy_error

        faculty = self.db.get_faculty_by_id(fid)
        if not faculty:
            return False, "Faculty account not found."

        stored_hash = faculty.get("password_hash") or ""
        stored_salt = faculty.get("password_salt") or ""

        if stored_hash and stored_salt:
            iterations = int(faculty.get("password_iterations") or 100000)
            if not verify_password(old_pwd, stored_hash, stored_salt, iterations):
                return False, "Incorrect current password."
        else:
            return False, "This account needs an administrator-assisted password reset."

        # Save new hashed password
        new_hash, new_salt = hash_password(new_pwd)
        self.db.update_faculty_password(fid, new_hash, new_salt, PASSWORD_ITERATIONS)
        return True, "Password successfully updated!"
