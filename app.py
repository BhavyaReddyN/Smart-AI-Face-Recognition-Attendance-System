"""
Lovely Professional University (LPU) - Smart Face Recognition Attendance System.
Designed with Frosted Glacier Glassmorphism, Single Circular LPU Seal (No Words Beside),
Strict Persistent SMS OTP Verification (No Bypasses, Exact Match Only),
and Subject-Specific Faculty Isolation.
"""

from datetime import datetime, timedelta
import hashlib
import html
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Optional, Tuple
import uuid
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

# Explicit modular imports
from core.detector import FaceDetector, DetectedFace
from core.preprocessor import FacePreprocessor
from core.embedder import FaceEmbedder
from core.matcher import SimilarityMatcher, MatchResult
from core.database import Database
from core.attendance_manager import AttendanceManager
from core.schedule_manager import ScheduleManager, PeriodSlot
from core.auth_manager import AuthManager
from core.anti_spoofing import AntiSpoofingDetector
from core.image_quality import (
    assess_face_image,
    face_box_is_large_enough,
    face_is_centered,
)
from core.webrtc_capture import (
    LatestFrameBuffer,
    has_fallback_resolution,
    webcam_constraints,
)
import core.config as config
from core.visualizer import GlacialVisualizer
from ui.components import (
    apply_lpu_glacial_css,
    render_lpu_hero_header,
    render_lpu_kpi,
    render_lpu_status_strip,
    get_round_logo_base64,
)

ROUND_LOGO_PATH = Path("ui/assets/lpu_round_logo.png")

# Streamlit Page Setup
st.set_page_config(
    page_title="LPU - Smart Face Recognition Attendance System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_lpu_glacial_css()


# Persistent face-recognition models cached; lightweight DB managers instantiated freshly.
@st.cache_resource
def load_face_recognition_models():
    """Caches heavy neural network weights once in memory."""
    detector = FaceDetector()
    embedder = FaceEmbedder()
    preprocessor = FacePreprocessor()
    return detector, embedder, preprocessor


detector, embedder, preprocessor = load_face_recognition_models()

# Always initialize database & managers directly
db = Database()
att_mgr = AttendanceManager(db=db)
sched_mgr = ScheduleManager(db=db)
auth_mgr = AuthManager(db=db)


def extract_roster_photo(image: np.ndarray, face: DetectedFace) -> np.ndarray:
    photo = preprocessor.extract_crop(image, face, pad_ratio=0.25)
    if photo.size == 0:
        raise ValueError("Could not crop the detected face for the roster photo.")
    return photo


def save_roster_photo(photo_path: Path, image: np.ndarray) -> bool:
    return cv2.imwrite(str(photo_path), image)


def get_frame_buffer(session_key: str) -> LatestFrameBuffer:
    state_key = f"{session_key}_frame_buffer"
    if state_key not in st.session_state:
        st.session_state[state_key] = LatestFrameBuffer()
    return st.session_state[state_key]


def render_webrtc_camera(
    key: str, frame_buffer: LatestFrameBuffer
):
    return webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=frame_buffer.video_frame_callback,
        on_video_ended=frame_buffer.clear,
        media_stream_constraints=webcam_constraints(),
        rtc_configuration={
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        },
        video_html_attrs={
            "autoPlay": True,
            "controls": False,
            "playsInline": True,
            "style": {
                "width": "100%",
                "maxHeight": "500px",
                "objectFit": "contain",
            },
        },
        async_processing=True,
    )


def validate_enrollment_image(
    image: np.ndarray,
) -> Tuple[Optional[DetectedFace], Optional[np.ndarray], Optional[str]]:
    detected = detector.detect(image)
    if len(detected) != 1:
        return None, None, "Each enrollment image must contain exactly one clearly detected face."

    face = detected[0]
    if not face_box_is_large_enough(face.box):
        return None, None, "Move closer so the face is at least 80 pixels wide and tall."
    if not face_is_centered(face.box, image.shape):
        return None, None, "Move the face into the center area of the camera preview."

    photo = extract_roster_photo(image, face)
    report = assess_face_image(photo)
    if not report.acceptable:
        return None, None, "; ".join(report.issues)
    return face, photo, None


def stop_native_camera():
    """Requests a graceful native-camera shutdown, then forces cleanup if needed."""
    process = st.session_state.get("native_camera_process")
    stop_file = st.session_state.get("native_camera_stop_file")
    errors = []

    if process is not None and process.poll() is None:
        if stop_file:
            try:
                Path(stop_file).touch(exist_ok=True)
            except OSError as exc:
                errors.append(f"Could not send the graceful stop signal: {exc}")
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    if stop_file:
        try:
            Path(stop_file).unlink(missing_ok=True)
        except OSError as exc:
            errors.append(f"Could not remove the temporary stop signal: {exc}")
    st.session_state.pop("native_camera_process", None)
    st.session_state.pop("native_camera_stop_file", None)
    return "; ".join(errors) if errors else None


# Session State Initialization
if "authenticated_faculty" not in st.session_state:
    st.session_state.authenticated_faculty = None
if "faculty_authenticated_at" not in st.session_state:
    st.session_state.faculty_authenticated_at = None
if "spoof_detector" not in st.session_state:
    st.session_state.spoof_detector = AntiSpoofingDetector()
spoof_detector = st.session_state.spoof_detector

if st.session_state.authenticated_faculty is not None:
    authenticated_at = st.session_state.faculty_authenticated_at
    try:
        session_expired = (
            not authenticated_at
            or datetime.now() - datetime.fromisoformat(authenticated_at) > timedelta(hours=8)
        )
    except (TypeError, ValueError):
        session_expired = True
    current_faculty = db.get_faculty_by_id(
        st.session_state.authenticated_faculty.get("faculty_id", "")
    )
    if session_expired or current_faculty is None:
        stop_native_camera()
        st.session_state.clear()
        st.rerun()
    st.session_state.authenticated_faculty = auth_mgr.public_profile(current_faculty)

if "metric" not in st.session_state:
    st.session_state.metric = config.DEFAULT_METRIC
if "cosine_threshold" not in st.session_state:
    st.session_state.cosine_threshold = config.COSINE_SIMILARITY_THRESHOLD
if "l2_threshold" not in st.session_state:
    st.session_state.l2_threshold = config.L2_DISTANCE_THRESHOLD
if "det_threshold" not in st.session_state:
    st.session_state.det_threshold = config.DETECTION_SCORE_THRESHOLD
if "cooldown_mins" not in st.session_state:
    st.session_state.cooldown_mins = config.ATTENDANCE_COOLDOWN_MINUTES
if "enable_antispoof" not in st.session_state:
    st.session_state.enable_antispoof = True

# Sync matcher with current session thresholds
matcher = SimilarityMatcher(
    metric=st.session_state.metric,
    cosine_threshold=st.session_state.cosine_threshold,
    l2_threshold=st.session_state.l2_threshold,
)
detector.set_score_threshold(st.session_state.det_threshold)
att_mgr.cooldown_minutes = st.session_state.cooldown_mins


# =============================================================
# VIEW 1: FACULTY / STAFF ID & PASSWORD AUTHENTICATION PORTAL
# =============================================================
if st.session_state.authenticated_faculty is None:
    col_l1, col_l2, col_l3 = st.columns([1, 2, 1])
    with col_l2:
        # Centered Single Round LPU Logo Seal (No Words Beside)
        b64_logo = get_round_logo_base64()
        if b64_logo:
            st.markdown(f"""
                <div style="text-align: center; margin-bottom: 16px;">
                    <img src="data:image/png;base64,{b64_logo}" width="110" style="border-radius: 50%;" />
                </div>
            """, unsafe_allow_html=True)

        st.markdown("""
            <div style="text-align: center; margin-bottom: 24px;">
                <h2 style="margin: 0; color: #f37023; font-weight: 700; font-size: 1.7rem;">
                    Faculty Attendance Portal
                </h2>
                <div style="font-size: 0.9rem; color: inherit; opacity: 0.75; margin-top: 6px;">
                    Sign in to manage your classes and attendance
                </div>
            </div>
        """, unsafe_allow_html=True)

        tab_login, tab_signup, tab_forgot, tab_change_password = st.tabs(
            ["Sign In", "Register", "Forgot Password", "Change Password"]
        )

        # TAB 1: SIGN IN WITH STAFF / USER ID & PASSWORD
        with tab_login:
            st.markdown("#### Enter your credentials:")
            login_ident = st.text_input("Staff / Faculty ID or Mobile Number:*", placeholder="e.g. EMP-001 or LPU-CSE-101", key="in_login_ident")
            login_pwd = st.text_input("Password:*", type="password", placeholder="Enter your password", key="in_login_pwd")

            if st.button("Sign In", type="primary", key="btn_login_submit"):
                if not login_ident.strip() or not login_pwd.strip():
                    st.error("Please enter both your Staff ID and password.")
                else:
                    ok, faculty_profile, msg = auth_mgr.login(login_ident, login_pwd)
                    if ok and faculty_profile:
                        st.session_state.authenticated_faculty = faculty_profile
                        st.session_state.faculty_authenticated_at = datetime.now().isoformat()
                        st.success(f"✅ Welcome back, {faculty_profile['name']}!")
                        st.balloons()
                        st.rerun()
                    else:
                        st.error(f"❌ {msg}")

        with tab_forgot:
            st.markdown("#### Forgot your password?")
            st.info(
                "For your account's protection, password resets are handled by the system "
                "administrator. Contact your administrator to verify your identity and reset "
                "your password. This app does not send password-reset codes."
            )

        with tab_change_password:
            st.markdown("#### Change your password")
            with st.form("login_change_password_form", clear_on_submit=True):
                change_faculty_id = st.text_input(
                    "Staff / Faculty ID:*", placeholder="Enter your registered Staff ID"
                )
                current_password = st.text_input("Current Password:*", type="password")
                new_password = st.text_input("New Password:*", type="password")
                confirm_new_password = st.text_input("Confirm New Password:*", type="password")
                change_password_submitted = st.form_submit_button("Update Password")

            if change_password_submitted:
                if not all((change_faculty_id, current_password, new_password, confirm_new_password)):
                    st.error("Please fill in all password fields.")
                elif new_password != confirm_new_password:
                    st.error("New passwords do not match.")
                else:
                    changed, change_message = auth_mgr.change_password(
                        change_faculty_id, current_password, new_password
                    )
                    if changed:
                        st.success(change_message)
                    else:
                        st.error(change_message)

        # TAB 2: CREATE FACULTY ACCOUNT WITH USER-DEFINED SUBJECT & PASSWORD
        with tab_signup:
            st.markdown("#### Create your Faculty Profile & Credentials:")
            st.caption("Each faculty member registers with their Staff ID, password, and assigned subject.")

            new_name = st.text_input("Full Name:*", placeholder="e.g. Dr. Rajesh Kumar", key="reg_name").strip()
            new_fac_id = st.text_input("Staff / Faculty ID / Employee Code:*", placeholder="e.g. LPU-CSE-401", key="reg_fac_id").strip()
            new_phone = st.text_input("Mobile Number (10 Digits):*", placeholder="e.g. 9876543210", key="reg_phone_in").strip()
            new_dept = st.selectbox("Department:*", ["Computer Science & Engineering", "Artificial Intelligence & Data Science", "Information Technology", "Electronics & Comm", "Mechanical", "Management"], key="reg_dept")

            st.markdown("##### 📚 Your Teaching Subject:")
            new_subject = st.text_input("Subject Name:* (Enter your subject)", placeholder="e.g. Advanced Operating Systems, Cloud Architecture, etc.", key="reg_subj").strip()
            new_code = st.text_input("Subject Course Code:*", placeholder="e.g. CSE325", key="reg_code").strip()

            st.markdown("##### 🔑 Create Password:")
            p_col1, p_col2 = st.columns(2)
            with p_col1:
                new_pwd = st.text_input("Create Password:*", type="password", placeholder="At least 10 characters, include a number", key="reg_pwd")
            with p_col2:
                confirm_pwd = st.text_input("Confirm Password:*", type="password", placeholder="Re-enter password", key="reg_confirm_pwd")

            if st.button("📝 Create Account & Register Subject", type="primary", key="btn_register_submit"):
                cleaned_reg = auth_mgr.clean_phone(new_phone)
                if not new_name or not new_fac_id or not new_subject or not new_pwd or not confirm_pwd:
                    st.error("Please fill in all mandatory fields (Name, Staff ID, Subject, and Password).")
                elif len(cleaned_reg) != 10:
                    st.error("Please enter a valid 10-digit mobile number.")
                elif new_pwd != confirm_pwd:
                    st.error("❌ Passwords do not match. Please retype carefully.")
                elif len(new_pwd) < 10 or not any(c.isalpha() for c in new_pwd) or not any(c.isdigit() for c in new_pwd):
                    st.error("❌ Password must be at least 10 characters and include at least one letter and one number.")
                else:
                    r_ok, created_fac, r_msg = auth_mgr.register_faculty(
                        faculty_id=new_fac_id,
                        name=new_name,
                        phone_number=cleaned_reg,
                        department=new_dept,
                        subject_name=new_subject,
                        subject_code=new_code or "N/A",
                        password=new_pwd,
                    )
                    if r_ok and created_fac:
                        st.session_state.authenticated_faculty = created_fac
                        st.session_state.faculty_authenticated_at = datetime.now().isoformat()
                        st.success(r_msg)
                        st.balloons()
                        st.rerun()
                    else:
                        st.error(f"❌ {r_msg}")

    st.stop()


# =============================================================
# VIEW 2: AUTHENTICATED FACULTY DASHBOARD
# =============================================================
faculty = st.session_state.authenticated_faculty
faculty_id = faculty["faculty_id"]
faculty_name = faculty["name"]
faculty_phone = faculty["phone_number"]
faculty_subject = faculty["subject_name"]
faculty_code = faculty.get("subject_code", "")
faculty_dept = faculty.get("department", "Computer Science & Engineering")

# SIDEBAR: SINGLE ROUND LPU SEAL & FACULTY DETAILS
b64_side_logo = get_round_logo_base64()
if b64_side_logo:
    st.sidebar.markdown(f"""
        <div style="text-align: center; margin-bottom: 14px;">
            <img src="data:image/png;base64,{b64_side_logo}" width="100" style="border-radius: 50%;" />
        </div>
    """, unsafe_allow_html=True)

st.sidebar.markdown(f"""
    <div style="background: rgba(243, 112, 35, 0.12); border: 1px solid #f37023; border-radius: 12px; padding: 14px; margin-bottom: 15px;">
        <div style="font-size: 0.72rem; color: #ff8533; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em;">LOGGED IN FACULTY</div>
        <div style="font-size: 1.05rem; font-weight: 700; color: inherit; margin-top: 2px;">{html.escape(faculty_name)}</div>
        <div style="font-size: 0.78rem; color: #ff8533; font-family: monospace;">🆔 ID: {html.escape(faculty_id)}</div>
        <div style="font-size: 0.78rem; color: inherit; opacity: 0.72; font-family: monospace;">📱 +91 {html.escape(faculty_phone)}</div>
        <div style="font-size: 0.80rem; color: inherit; opacity: 0.85; font-weight: 600; margin-top: 6px;">📚 Subject: {html.escape(faculty_subject)}</div>
        <div style="font-size: 0.74rem; color: inherit; opacity: 0.72;">🏫 {html.escape(faculty_dept)}</div>
    </div>
""", unsafe_allow_html=True)

if st.sidebar.button("🚪 Sign Out (Switch Faculty)", type="secondary"):
    stop_native_camera()
    st.session_state.clear()
    st.rerun()

menu = st.sidebar.radio(
    "Faculty Navigation",
    [
        "📸 Face Scanner & Attendance",
        "📅 My Subject Timetable",
        "📊 Subject Analytics & Shortage",
        "👤 Student Enrollment",
        "🗂️ Student Roster Gallery",
    ],
    index=0,
)

st.sidebar.markdown("---")
gallery = db.get_gallery(faculty_id=faculty_id)
unassigned_student_count = len(db.get_unassigned_users())
if unassigned_student_count:
    st.sidebar.warning(
        f"{unassigned_student_count} legacy student record(s) have no faculty owner and are hidden. "
        "Ask an administrator to assign them."
    )
st.sidebar.markdown(f"""
    <div style="background: rgba(0, 242, 254, 0.06); border: 1px solid rgba(0, 242, 254, 0.25); border-radius: 10px; padding: 10px; margin-bottom: 10px;">
        <div style="font-size: 0.72rem; color: inherit; opacity: 0.72;">Enrolled Students</div>
        <div style="font-size: 1.2rem; font-weight: 700; color: inherit;">{len(gallery)} Students</div>
    </div>
""", unsafe_allow_html=True)

faculty_subjects = sched_mgr.get_all_distinct_subjects(
    faculty_id=faculty_id, faculty_phone=faculty_phone
)
if faculty_subject not in faculty_subjects:
    faculty_subjects.append(faculty_subject)
subject_summary = att_mgr.get_daily_summary(subject=faculty_subject, faculty_id=faculty_id)
st.sidebar.markdown(f"""
    <div style="background: rgba(56, 239, 125, 0.06); border: 1px solid rgba(56, 239, 125, 0.25); border-radius: 10px; padding: 10px;">
        <div style="font-size: 0.72rem; color: inherit; opacity: 0.72;">{html.escape(faculty_subject[:16])} Attendance</div>
        <div style="font-size: 1.2rem; font-weight: 700; color: inherit;">{subject_summary['attendance_rate']}%</div>
        <div style="font-size: 0.70rem; color: #ff8533;">{subject_summary['total_present']} Checked In Today</div>
    </div>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# TAB 1: FACE SCANNER & ATTENDANCE (FACULTY SUBJECT SCOPED)
# -------------------------------------------------------------
if menu == "📸 Face Scanner & Attendance":
    render_lpu_hero_header(faculty_name=faculty_name, subject_name=faculty_subject)

    now = datetime.now()
    current_day = now.strftime("%A")
    current_time_str = now.strftime("%H:%M")

    # Resolve timetable slot specifically for this faculty's subject
    st.markdown("#### Select one of your assigned subjects")
    target_subject = st.selectbox(
        "Subject for attendance:",
        faculty_subjects,
        index=faculty_subjects.index(faculty_subject),
        key="scanner_subject",
    )
    active_slot = sched_mgr.get_current_period(
        faculty_id=faculty_id,
        faculty_phone=faculty_phone,
        subject_name=target_subject,
        dt=now,
    )
    upcoming_slot = sched_mgr.get_upcoming_period(
        faculty_id=faculty_id,
        faculty_phone=faculty_phone,
        subject_name=target_subject,
        dt=now,
    )

    slot_label = f"{active_slot['period_name']}: {target_subject}" if active_slot else f"Manual Period: {target_subject}"
    render_lpu_status_strip(active_period=f"{current_day} | {slot_label}")

    col_sched1, col_sched2 = st.columns([2, 1])

    with col_sched1:
        if active_slot:
            st.markdown(f"""
                <div style="background: rgba(243, 112, 35, 0.12); border: 1px solid #f37023; border-radius: 12px; padding: 14px 18px; margin-bottom: 15px;">
                    <span style="color: #ff8533; font-weight: 700; font-size: 0.85rem; letter-spacing: 0.08em;">● ONGOING CLASS FOR {html.escape(faculty_name.upper())}</span>
                    <h3 style="margin: 2px 0; color: inherit;">{html.escape(active_slot['period_name'])}: {html.escape(active_slot['subject_name'])}</h3>
                    <span style="color: inherit; opacity: 0.8; font-size: 0.85rem;">Class Time: {html.escape(active_slot['start_time'])} - {html.escape(active_slot['end_time'])} | Dept: {html.escape(active_slot['department'])}</span>
                </div>
            """, unsafe_allow_html=True)
            target_period = active_slot["period_name"]
            period_start = active_slot["start_time"]
        else:
            up_text = f"Next scheduled class: {html.escape(upcoming_slot['period_name'])} ({html.escape(upcoming_slot['start_time'])})" if upcoming_slot else "No more timetable slots today"
            st.markdown(f"""
                <div style="background: rgba(0, 242, 254, 0.08); border: 1px solid rgba(0, 242, 254, 0.35); border-radius: 12px; padding: 14px 18px; margin-bottom: 15px;">
                    <span style="color: inherit; font-weight: 600; font-size: 0.85rem;">Outside scheduled timetable hours</span>
                    <h4 style="margin: 2px 0; color: inherit;">{current_day}, {current_time_str}</h4>
                    <span style="color: inherit; opacity: 0.8; font-size: 0.85rem;">{up_text}</span>
                </div>
            """, unsafe_allow_html=True)
            target_period = "Period 1"
            period_start = None

    with col_sched2:
        subject_slots = sched_mgr.get_all_slots(
            faculty_id=faculty_id,
            faculty_phone=faculty_phone,
            subject_name=target_subject,
        )
        period_options = sorted({slot["period_name"] for slot in subject_slots}) or ["Manual Period"]
        if active_slot and active_slot["period_name"] in period_options:
            selected_period_index = period_options.index(active_slot["period_name"])
        else:
            selected_period_index = 0
        target_period = st.selectbox(
            "Select Period for Attendance:",
            period_options,
            index=selected_period_index,
        )
        matching_slot = next((slot for slot in subject_slots if slot["period_name"] == target_period), None)
        period_start = matching_slot["start_time"] if matching_slot else None

    safe_target_subject = html.escape(target_subject)
    st.markdown(
        f"🎯 **Subject locked to:** {safe_target_subject} ({html.escape(target_period)})"
    )
    st.markdown("---")

    cam_mode = st.radio(
        "Biometric Sensor Source:",
        [
            "🌐 Browser Web Camera (Live Preview)",
            "🖥️ Native Live Camera",
            "📁 Upload Classroom Photo",
        ],
        horizontal=True,
    )

    input_image = None
    webcam_capture = False
    allow_unverified_photo_attendance = False
    frame_token = None

    if cam_mode == "🌐 Browser Web Camera (Live Preview)":
        st.caption(
            "Start the live preview, select a camera if needed, then take a photo. "
            "The browser requests 1920×1080 with a 1280×720 minimum."
        )
        attendance_buffer = get_frame_buffer("attendance")
        webrtc_ctx = render_webrtc_camera(
            "attendance-webrtc-camera", attendance_buffer
        )
        if st.button("Take Photo", type="primary", key="take_attendance_photo"):
            if not webrtc_ctx.state.playing:
                st.warning("Start the camera and wait for the live preview before taking a photo.")
            else:
                captured_frame = attendance_buffer.capture()
                if captured_frame is None:
                    st.warning("The camera has not delivered a frame yet. Wait for the preview and try again.")
                else:
                    height, width = captured_frame.shape[:2]
                    st.caption(f"Captured frame: {width}×{height}")
                    if not has_fallback_resolution(captured_frame):
                        st.warning(
                            "The camera returned less than 1280×720. Attendance will continue "
                            "with the original frame; check the camera selection or device settings."
                        )
                    input_image = captured_frame
                    webcam_capture = True
                    frame_token = hashlib.sha256(input_image.tobytes()).hexdigest()
    elif cam_mode == "🖥️ Native Live Camera":
        st.caption(
            "Opens a separate live preview. Stop it with the window's Stop Camera button, "
            "the X, or ESC; attendance remains limited to your assigned students."
        )
        native_process = st.session_state.get("native_camera_process")
        native_running = native_process is not None and native_process.poll() is None
        notice = st.session_state.pop("native_camera_notice", None)
        if notice:
            if notice[0] == "error":
                st.error(notice[1])
            else:
                st.success(notice[1])

        if native_running:
            st.success("Native camera is running.")
            if st.button("Stop Camera", type="secondary", key="stop_native_camera"):
                stop_error = stop_native_camera()
                st.session_state.native_camera_notice = (
                    ("error", stop_error)
                    if stop_error
                    else ("success", "Camera stopped. You are back on the Attendance dashboard.")
                )
                st.rerun()
        else:
            if native_process is not None:
                exit_code = native_process.poll()
                if exit_code == 0:
                    st.info("The live preview has closed. You are back on the Attendance dashboard.")
                else:
                    st.error(
                        "The live camera could not start or stopped unexpectedly. Check Windows "
                        "camera privacy permissions and close other applications using the webcam."
                    )

            if st.button("Start Native Camera", type="primary", key="start_native_camera"):
                project_root = Path(__file__).resolve().parent
                stop_path = Path(tempfile.gettempdir()) / (
                    f"attendance_pro_stop_{uuid.uuid4().hex}.signal"
                )
                command = [
                    sys.executable,
                    str(project_root / "cli.py"),
                    "live",
                    "--camera",
                    str(config.DEFAULT_CAMERA_INDEX),
                    "--metric",
                    str(st.session_state.metric),
                    "--subject",
                    target_subject,
                    "--period",
                    target_period,
                    "--faculty-id",
                    str(faculty_id),
                    "--faculty-phone",
                    str(faculty_phone),
                    "--stop-file",
                    str(stop_path),
                ]
                if not st.session_state.enable_antispoof:
                    command.append("--no-spoof")

                try:
                    process = subprocess.Popen(
                        command,
                        cwd=str(project_root),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError as exc:
                    st.error(f"Could not launch the live camera: {exc}")
                else:
                    st.session_state.native_camera_process = process
                    st.session_state.native_camera_stop_file = str(stop_path)
                    st.rerun()
    else:
        up_file = st.file_uploader("Upload Classroom Photo (JPG, PNG):", type=["jpg", "jpeg", "png"])
        if up_file is not None:
            pil_up = Image.open(up_file)
            input_image = cv2.cvtColor(np.array(pil_up), cv2.COLOR_RGB2BGR)
            if st.session_state.enable_antispoof:
                st.warning("Uploaded still images cannot provide liveness evidence.")
                allow_unverified_photo_attendance = st.checkbox(
                    "Allow attendance from uploaded photos without liveness verification",
                    value=False,
                    help="This applies to uploaded photos during this session. Use only when you have independently verified the person is present.",
                    key="allow_unverified_photo_attendance",
                )

    if input_image is not None:
        repeated_capture = (
            webcam_capture
            and st.session_state.get("last_liveness_frame_token") == frame_token
        )
        if webcam_capture and not repeated_capture:
            st.session_state.last_liveness_frame_token = frame_token
        with st.spinner(f"Extracting 128-D Embeddings and logging for {faculty_subject}..."):
            faces = detector.detect(input_image)
            track_ids = spoof_detector.assign_track_ids(faces) if webcam_capture else []

            st.markdown(f"### ⚡ Face Recognition: <span style='color: #f37023;'>{len(faces)} Target(s) Acquired</span>", unsafe_allow_html=True)

            if not faces:
                st.warning("No face detected by YuNet. Face camera under clear lighting.")
            else:
                annotated_img = input_image.copy()
                match_results = []

                cols_display = st.columns([5, 3])

                for idx, face in enumerate(faces):
                    x, y, bw, bh = face.box
                    face_crop = input_image[y:y + bh, x:x + bw]
                    quality_report = assess_face_image(face_crop)
                    if quality_report.issues:
                        st.warning(
                            f"Face {idx + 1} image-quality warning: "
                            + "; ".join(quality_report.issues)
                        )

                    # Anti-spoofing check
                    is_live = True
                    liveness_reason = "Live Human"
                    liveness_pending = False
                    if st.session_state.enable_antispoof and face_crop.size > 0:
                        if webcam_capture and not repeated_capture:
                            liveness = spoof_detector.check_liveness(face_crop, face, track_id=track_ids[idx])
                            is_live = liveness.is_live
                            liveness_reason = liveness.reason
                        elif webcam_capture:
                            is_live = False
                            liveness_reason = "Capture a new webcam frame to continue liveness verification."
                        elif allow_unverified_photo_attendance:
                            liveness_reason = "Still photo accepted without liveness verification."
                        else:
                            is_live = False
                            liveness_reason = "Confirm still-photo attendance to continue without liveness verification."
                        liveness_pending = liveness_reason.startswith("Collecting") or liveness_reason.startswith("Capture a new")

                    # 128D Embedding extraction & similarity match
                    embedding = embedder.process_face(input_image, face)
                    match_res = matcher.match(embedding, gallery)

                    # Mark attendance scoped to this specific faculty's subject & period
                    if not is_live:
                        status_str = f"BLOCKED: {liveness_reason}"
                        status_color = "#ff4444"
                    elif match_res.is_match:
                        success, log_msg, rec = att_mgr.mark_attendance(
                            user_id=match_res.user_id,
                            confidence=match_res.confidence,
                            metric=st.session_state.metric,
                            subject=target_subject,
                            period=target_period,
                            period_start_time=period_start,
                            faculty_id=faculty_id,
                        )
                        status_str = log_msg
                        status_color = "#38ef7d" if success else "#ffbb33"
                    else:
                        status_str = "Unknown Identity - Unregistered in LPU Roster"
                        status_color = "#f37023"

                    # Render LPU Glacial HUD overlay
                    annotated_img = GlacialVisualizer.render_hud_overlay(
                        image=annotated_img,
                        face=face,
                        match=match_res,
                        is_live=is_live,
                        subject=target_subject,
                        period=target_period,
                        liveness_pending=liveness_pending,
                    )

                    match_results.append({
                        "face_idx": idx + 1,
                        "name": match_res.name,
                        "user_id": match_res.user_id or "UNREGISTERED",
                        "confidence": match_res.confidence,
                        "score": match_res.score,
                        "status_str": status_str,
                        "status_color": status_color,
                        "is_live": is_live,
                    })

                with cols_display[0]:
                    rgb_hud = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                    st.image(rgb_hud, caption=f"LPU HUD Output ({target_subject})", use_container_width=True)

                with cols_display[1]:
                    st.markdown(f"#### 🔬 Verified Attendees for {safe_target_subject}")
                    for m in match_results:
                        safe_name = html.escape(m["name"])
                        safe_user_id = html.escape(m["user_id"])
                        safe_status = html.escape(m["status_str"])
                        st.markdown(f"""
                            <div class="lpu-card" style="margin-bottom: 12px; border-left: 4px solid {m['status_color']};">
                                <div style="display: flex; justify-content: space-between; align-items: center;">
                                    <strong style="font-size: 1.05rem; color: inherit;">{safe_name}</strong>
                                    <span style="font-size: 0.85rem; opacity: 0.75;">{m['confidence']:.1f}% confidence</span>
                                </div>
                                <div style="font-size: 0.8rem; color: inherit; opacity: 0.72; margin-top: 4px;">
                                    Roll No: <code>{safe_user_id}</code> | Subject: <code>{safe_target_subject}</code>
                                </div>
                                <div style="font-size: 0.82rem; color: {m['status_color']}; font-weight: 600; margin-top: 6px;">
                                    {safe_status}
                                </div>
                            </div>
                        """, unsafe_allow_html=True)


# -------------------------------------------------------------
# TAB 2: MY SUBJECT TIMETABLE (FACULTY-DEFINED SLOTS)
# -------------------------------------------------------------
elif menu == "📅 My Subject Timetable":
    st.markdown(f"### 📅 Weekly Schedule for **{faculty_subject}** ({faculty_name})")

    tab_my_sched, tab_add_slot = st.tabs(["📋 View My Timetable Slots", "➕ Add Class Period Slot"])

    with tab_my_sched:
        my_slots = sched_mgr.get_all_slots(faculty_id=faculty_id, faculty_phone=faculty_phone)

        if my_slots:
            df_my = pd.DataFrame(my_slots)[["id", "day_of_week", "period_name", "subject_name", "department", "start_time", "end_time"]]
            df_my.columns = ["Slot ID", "Day of Week", "Period", "Subject", "Department", "Start Time", "End Time"]
            st.dataframe(df_my, use_container_width=True)

            del_c1, _ = st.columns([1, 3])
            with del_c1:
                del_slot_id = st.selectbox("Delete Period Slot:", [s["id"] for s in my_slots])
                if st.button("Delete Slot", type="secondary"):
                    sched_mgr.delete_slot(
                        del_slot_id, faculty_id=faculty_id, faculty_phone=faculty_phone
                    )
                    st.warning(f"Deleted Slot #{del_slot_id}")
                    st.rerun()
        else:
            st.info(f"No timetable slots added yet for {faculty_subject}. Add your weekly periods in the tab below.")

    with tab_add_slot:
        st.subheader(f"Add a new class timing for: {faculty_subject}")
        with st.form("add_my_slot_form"):
            f_col1, f_col2 = st.columns(2)
            with f_col1:
                slot_day = st.selectbox("Day of Week:", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"])
                slot_period_name = st.text_input("Period Name:", value="Period 1")
                slot_subject = st.text_input("Subject Name:", value=faculty_subject)
                slot_code = st.text_input("Subject Course Code:", value=faculty_code or "N/A")
            with f_col2:
                tc1, tc2 = st.columns(2)
                with tc1:
                    slot_start = st.text_input("Start Time (HH:MM):", value="09:00")
                with tc2:
                    slot_end = st.text_input("End Time (HH:MM):", value="10:00")

            if st.form_submit_button("Add Subject Timetable Slot", type="primary"):
                try:
                    sched_mgr.add_slot(
                        day_of_week=slot_day,
                        period_name=slot_period_name,
                        subject_code=slot_code,
                        subject_name=slot_subject,
                        department=faculty_dept,
                        start_time=slot_start,
                        end_time=slot_end,
                        faculty_phone=faculty_phone,
                        faculty_id=faculty_id,
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.success(f"Added {slot_period_name} ({slot_start} - {slot_end}) on {slot_day} for {slot_subject}!")
                    st.rerun()


# -------------------------------------------------------------
# TAB 3: SUBJECT ATTENDANCE ANALYTICS & 75% SHORTAGE
# -------------------------------------------------------------
elif menu == "📊 Subject Analytics & Shortage":
    st.markdown(f"### 📊 Attendance Records & Shortage Tracker for **{faculty_subject}**")

    q_date = st.date_input("Filter by Date:", value=datetime.now()).strftime("%Y-%m-%d")

    analytics_subject = st.selectbox("Subject:", faculty_subjects, key="analytics_subject")
    summary = att_mgr.get_daily_summary(
        date_str=q_date, subject=analytics_subject, faculty_id=faculty_id
    )

    # Glacial KPI Cards for this faculty's subject
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_lpu_kpi("Enrolled Students", str(summary["total_registered"]), "In active roster", icon="👥", border_color="#f37023")
    with k2:
        render_lpu_kpi(f"Present ({analytics_subject[:10]})", str(summary["total_present"]), f"{summary['attendance_rate']}% of roster", icon="✅", border_color="#38ef7d")
    with k3:
        render_lpu_kpi("Absent Students", str(summary["total_absent"]), "Requires follow-up", icon="❌", border_color="#ff5555")
    with k4:
        render_lpu_kpi("On Time Rate", f"{summary['present_count']}", f"{summary['late_count']} Late check-ins", icon="⏱️", border_color="#ffaa00")

    st.markdown("---")

    t_logs, t_shortage = st.tabs([f"📋 {analytics_subject} Logs ({q_date})", f"⚠️ 75% Attendance Shortage Tracker ({analytics_subject})"])

    with t_logs:
        exp1, exp2, _ = st.columns([1, 1, 3])
        with exp1:
            csv_f = att_mgr.export_to_csv(q_date, subject=analytics_subject, faculty_id=faculty_id)
            with open(csv_f, "rb") as f:
                st.download_button("📥 Download CSV Report", f.read(), f"attendance_{analytics_subject}_{q_date}.csv", "text/csv")
        with exp2:
            xlsx_f = att_mgr.export_to_excel(q_date, subject=analytics_subject, faculty_id=faculty_id)
            with open(xlsx_f, "rb") as f:
                st.download_button("📊 Download Excel Report", f.read(), f"attendance_{analytics_subject}_{q_date}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        if summary["records"]:
            df = pd.DataFrame(summary["records"])[["user_id", "name", "subject", "period", "timestamp", "status", "confidence"]]
            df.columns = ["Roll No / ID", "Name", "Subject", "Period", "Timestamp", "Status", "Confidence (%)"]
            st.dataframe(df, use_container_width=True)
        else:
            st.info(f"No records logged for {faculty_subject} on {q_date}.")

    with t_shortage:
        st.subheader(f"⚠️ Mandatory 75% Attendance Shortage Monitor for: {analytics_subject}")
        st.caption(f"Students with attendance below 75% in {analytics_subject} are flagged for debarment warning.")

        student_analytics = att_mgr.get_student_subject_analytics(
            faculty_id=faculty_id, subject=analytics_subject
        )

        if student_analytics:
            shortage_rows = []
            for s in student_analytics:
                subj_data = s["subject_breakdown"].get(analytics_subject, {"attended": 0, "conducted": 0, "percentage": 0.0})
                rate = subj_data["percentage"]
                is_short = rate < 75.0

                shortage_rows.append({
                    "Roll No / ID": s["user_id"],
                    "Student Name": s["name"],
                    "Department": s["department"],
                    "Sessions Attended": f"{subj_data['attended']} / {subj_data['conducted']}",
                    f"{analytics_subject} Attendance Rate": f"{rate}%",
                    "Eligibility Status": "⚠️ ATTENDANCE SHORTAGE (< 75%)" if is_short else "✅ ELIGIBLE (>= 75%)",
                })
            df_sh = pd.DataFrame(shortage_rows)
            st.dataframe(df_sh, use_container_width=True)


# -------------------------------------------------------------
# TAB 4: STUDENT ENROLLMENT
# -------------------------------------------------------------
elif menu == "👤 Student Enrollment":
    st.markdown("### 👤 LPU Student Biometric Identity Enrollment")

    if "enrollment_capture_images" not in st.session_state:
        st.session_state.enrollment_capture_images = []

    col_f, col_c = st.columns(2)
    with col_f:
        st.subheader("Student Credentials")
        r_id = st.text_input("Registration / Roll No (e.g. 12204567)*").strip()
        r_name = st.text_input("Full Name*", placeholder="e.g. Aryan Sharma").strip()
        r_dept = st.selectbox("Department / School*", ["Computer Science & Engineering", "Artificial Intelligence & Data Science", "Information Technology", "General"])
        r_email = st.text_input("LPU Email Address:", placeholder="aryan.12204567@lpu.in").strip()
        src_mode = st.radio("Capture Lens:", ["Webcam Burst (3-5 Angles)", "Photo Upload (3-5 Images)"], horizontal=True)

    with col_c:
        st.subheader("Face Photos (3-5 distinct views)")
        st.caption(
            "Capture front, slight left, and slight right views. Keep one face centered, "
            "in focus, and evenly lit."
        )
        reg_images = []
        if src_mode == "Webcam Burst (3-5 Angles)":
            captured_images = st.session_state.enrollment_capture_images
            if len(captured_images) < 5:
                enrollment_buffer = get_frame_buffer("enrollment")
                webrtc_ctx = render_webrtc_camera(
                    "enrollment-webrtc-camera", enrollment_buffer
                )
                st.caption(
                    "Use the camera selector beside the live controls to switch devices. "
                    "The stream requests up to 1920×1080 with a 1280×720 minimum."
                )
                if st.button("Take Photo", type="primary", key="take_enrollment_photo"):
                    if not webrtc_ctx.state.playing:
                        st.warning("Start the camera and wait for the live preview before taking a photo.")
                    else:
                        image = enrollment_buffer.capture()
                        if image is None:
                            st.warning("The camera has not delivered a frame yet. Wait for the preview and try again.")
                        else:
                            height, width = image.shape[:2]
                            st.caption(f"Captured frame: {width}×{height}")
                            if not has_fallback_resolution(image):
                                st.error(
                                    "This camera returned less than 1280×720. The photo was not "
                                    "added; choose a camera that supports at least 720p."
                                )
                            else:
                                _, _, quality_error = validate_enrollment_image(image)
                                if quality_error:
                                    st.warning(f"Photo not added: {quality_error}.")
                                else:
                                    captured_images.append(image)
                                    st.session_state.enrollment_capture_images = captured_images
                                    st.rerun()
            else:
                st.success("Five views captured. The enrollment camera is stopped.")
            st.write(f"Distinct views captured: {len(captured_images)} / 5 (minimum 3)")
            if captured_images and st.button("Clear Captures"):
                st.session_state.enrollment_capture_images = []
                st.rerun()
            reg_images = list(captured_images)
            if reg_images:
                st.image(
                    cv2.cvtColor(reg_images[-1], cv2.COLOR_BGR2RGB),
                    caption="Most recently accepted full-resolution capture",
                    width=420,
                )
        else:
            up_files = st.file_uploader(
                "Upload 3-5 distinct face images (JPG, PNG):",
                type=["jpg", "png", "jpeg"],
                accept_multiple_files=True,
            )
            if up_files:
                for up_file in up_files:
                    pil_image = ImageOps.exif_transpose(Image.open(up_file)).convert("RGB")
                    reg_images.append(cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR))

    st.write(f"Enrollment progress: {len(reg_images)} / 3 minimum face photos")
    st.progress(min(len(reg_images) / 3, 1.0))
    st.markdown("---")

    missing_requirements = []
    if not r_id:
        missing_requirements.append("enter the student's registration / roll number")
    if not r_name:
        missing_requirements.append("enter the student's full name")
    if len(reg_images) < 3:
        missing_requirements.append(f"add {3 - len(reg_images)} more valid face photo(s)")
    if len(reg_images) > 5:
        missing_requirements.append("use no more than 5 face photos")

    if missing_requirements:
        if len(reg_images) > 5:
            st.error("Use no more than 5 enrollment images.")
        else:
            st.info("To enroll: " + "; ".join(missing_requirements) + ".")
        st.button(
            "Enroll Student",
            type="primary",
            disabled=True,
            help="Complete the student details and add at least 3 valid, distinct face photos.",
            key="confirm_student_enrollment",
        )
    elif db.get_user(r_id) is not None:
        st.error(f"Student ID {html.escape(r_id)} already exists. Existing profile and face data were not changed.")
        st.button(
            "Enroll Student",
            type="primary",
            disabled=True,
            help="This registration number is already in use.",
            key="confirm_student_enrollment",
        )
    else:
        embeddings = []
        roster_photo = None
        image_hashes = set()
        enrollment_error = None
        for sample in reg_images:
            sample_hash = hashlib.sha256(sample.tobytes()).hexdigest()
            if sample_hash in image_hashes:
                enrollment_error = "Each enrollment image must be distinct; duplicate captures were found."
                break
            image_hashes.add(sample_hash)
            face, photo, quality_error = validate_enrollment_image(sample)
            if quality_error:
                enrollment_error = quality_error
                break
            if face is None or photo is None:
                enrollment_error = "The face photo could not be validated. Please capture it again."
                break
            if roster_photo is None:
                roster_photo = photo
            aligned = embedder.align_and_crop(sample, face)
            embeddings.append(embedder.extract_embedding(aligned))

        if enrollment_error:
            st.error(enrollment_error)
            st.button(
                "Enroll Student",
                type="primary",
                disabled=True,
                help="Fix the photo validation issue before enrolling.",
                key="confirm_student_enrollment",
            )
        else:
            prev_c1, prev_c2 = st.columns([1, 3])
            with prev_c1:
                st.image(
                    cv2.cvtColor(roster_photo, cv2.COLOR_BGR2RGB),
                    caption="Full-resolution roster photo preview",
                    width=220,
                )
            with prev_c2:
                st.write(f"**Student:** {html.escape(r_name)} (`{html.escape(r_id)}`)")
                st.write(f"**Department:** {html.escape(r_dept)}")
                st.write(f"**Distinct views:** {len(embeddings)}")

            if st.button("Enroll Student", type="primary", key="confirm_student_enrollment"):
                composite_embedding = embedder.average_embeddings(embeddings)
                photo_dest = config.FACES_DIR / f"{uuid.uuid4().hex}.png"
                if not save_roster_photo(photo_dest, roster_photo):
                    st.error("Could not save the enrolled face image; no student record was created.")
                else:
                    try:
                        db.add_user(
                            r_id,
                            r_name,
                            r_dept,
                            composite_embedding,
                            r_email,
                            str(photo_dest),
                            faculty_id=faculty_id,
                        )
                    except sqlite3.IntegrityError:
                        photo_dest.unlink(missing_ok=True)
                        st.error("That student ID is already registered. Existing face data was not changed.")
                    except (OSError, ValueError, sqlite3.Error) as exc:
                        photo_dest.unlink(missing_ok=True)
                        st.error(f"Enrollment failed: {exc}")
                    else:
                        st.session_state.enrollment_capture_images = []
                        st.success(f"Successfully registered {html.escape(r_name)} into your roster.")
                        st.balloons()


# -------------------------------------------------------------
# TAB 5: STUDENT ROSTER GALLERY
# -------------------------------------------------------------
elif menu == "🗂️ Student Roster Gallery":
    st.markdown("### 🗂️ LPU Enrolled Students Gallery")

    users = db.get_all_users(faculty_id=faculty_id)
    st.markdown(f"**Total Registered Students:** {len(users)}")

    if not users:
        st.info("No students enrolled yet. Head to 'Student Enrollment' to add students.")
    else:
        g_cols = st.columns(3)
        for idx, u in enumerate(users):
            with g_cols[idx % 3]:
                safe_name = html.escape(u["name"])
                safe_user_id = html.escape(u["user_id"])
                safe_department = html.escape(u["department"])
                st.markdown(f"""
                    <div class="lpu-card" style="text-align: center; margin-bottom: 16px;">
                        <div style="font-weight: 700; color: inherit; font-size: 1.05rem; margin-top: 8px;">{safe_name}</div>
                        <div style="font-size: 0.8rem; color: #ff8533; font-family: monospace;">ROLL: {safe_user_id}</div>
                        <div style="font-size: 0.78rem; color: inherit; opacity: 0.72;">{safe_department}</div>
                        <div style="font-size: 0.72rem; color: inherit; opacity: 0.72; margin-top: 4px;">Registered: {u['created_at'][:10]}</div>
                    </div>
                """, unsafe_allow_html=True)
                p_path = Path(u.get("photo_path", ""))
                if p_path.exists():
                    st.image(str(p_path), width=220)
                with st.expander("Update roster photo"):
                    with st.form(
                        f"replace_photo_form_{u['user_id']}",
                        clear_on_submit=True,
                    ):
                        uploaded_photo = st.file_uploader(
                            "Upload a clear, close-up photo with one face",
                            type=["jpg", "jpeg", "png"],
                            key=f"replace_photo_file_{u['user_id']}",
                        )
                        replace_photo = st.form_submit_button("Update Photo")

                    if replace_photo:
                        if uploaded_photo is None:
                            st.error("Choose a photo before updating.")
                        else:
                            new_photo_path = None
                            try:
                                uploaded_rgb = np.array(
                                    ImageOps.exif_transpose(
                                        Image.open(uploaded_photo)
                                    ).convert("RGB")
                                )
                                uploaded_bgr = cv2.cvtColor(
                                    uploaded_rgb, cv2.COLOR_RGB2BGR
                                )
                                _, photo_crop, quality_error = validate_enrollment_image(
                                    uploaded_bgr
                                )
                                if quality_error:
                                    st.error(f"The photo was not saved: {quality_error}.")
                                else:
                                    if photo_crop is None:
                                        raise ValueError(
                                            "Could not crop the detected face for the roster photo."
                                        )
                                    new_photo_path = (
                                        config.FACES_DIR / f"{uuid.uuid4().hex}.png"
                                    )
                                    if not save_roster_photo(
                                        new_photo_path, photo_crop
                                    ):
                                        raise OSError(
                                            "Could not save the updated roster photo."
                                        )
                                    if not db.update_user_photo(
                                        u["user_id"],
                                        str(new_photo_path),
                                        faculty_id,
                                    ):
                                        new_photo_path.unlink(missing_ok=True)
                                        st.error(
                                            "Could not update this student's photo in your roster."
                                        )
                                    else:
                                        st.success("Roster photo updated.")
                                        st.rerun()
                            except (OSError, ValueError, cv2.error, sqlite3.Error) as exc:
                                if new_photo_path is not None:
                                    new_photo_path.unlink(missing_ok=True)
                                st.error(f"Could not update the roster photo: {exc}")
                if st.button("Delete Student", key=f"del_u_{u['user_id']}", type="secondary"):
                    db.delete_user(u["user_id"], faculty_id=faculty_id)
                    st.warning(f"Deleted {u['name']}")
                    st.rerun()


# -------------------------------------------------------------
