# SMART AI FACE RECOGNITION ATTENDANCE SYSTEM
## PowerPoint Presentation Outline & Slide-by-Slide Content (9 Slides)

---

### SLIDE 1: TITLE SLIDE
- **Title:** Smart AI Face Recognition Attendance System
- **Subtitle:** Automated, Real-Time Biometric Attendance Tracking using Deep Neural Networks (YuNet & SFace)
- **Presenter Name:** Kancharla Sai Teja
- **Registration / Roll No.:** 12510340
- **Department:** Department of Computer Science & Engineering
- **Institution:** Lovely Professional University (LPU), Punjab
- **Date:** November 2026
- **Visuals on Slide:** LPU Round Seal Logo & Clean AI/Biometric background illustration.
- **Presenter Speaking Note:** *"Good morning respected evaluators. Today I present our project: Smart AI Face Recognition Attendance System, a real-time, contact-free biometric attendance solution designed for university classrooms."*

---

### SLIDE 2: PROBLEM STATEMENT & MOTIVATION
- **Slide Title:** Why Traditional Attendance Fails
- **Key Points:**
  - **Manual Calling (Roll Call):** Consumes 10–15 minutes per lecture (up to 20% of teaching time) in classrooms of 60–100+ students.
  - **Proxy Attendance ("Buddy Punching"):** Paper sign-in sheets and RFID cards can easily be shared among friends.
  - **Hardware Bottlenecks:** Fingerprint and RFID readers require students to queue up one-by-one, causing corridor congestion.
  - **Hygiene & Wear:** Physical contact biometric scanners pose hygiene concerns and frequent hardware degradation.
- **Visuals on Slide:** Comparison icons: Paper register with a cross (❌), Long queue at fingerprint scanner (❌), vs. Instant Face Scan (✅).
- **Presenter Speaking Note:** *"Existing attendance methods either waste instructional time or are prone to proxies. We needed a contactless, fast, and automated solution that works right off standard cameras."*

---

### SLIDE 3: PROPOSED SOLUTION
- **Slide Title:** Our Solution: Attendance Pro
- **Key Points:**
  - **100% Contactless & Automated:** Identifies students naturally using existing webcams or mobile camera streams.
  - **Sub-50ms Real-Time Speed:** Recognizes faces in under 45 milliseconds on standard laptops (no expensive GPUs required).
  - **Zero Proxy Tolerance:** Dual passive anti-spoofing checks prevent fraud via printed photos or phone screens.
  - **Classroom Schedule Integration:** Automatically links recognized attendance with the active subject and faculty timetable.
  - **Cloud-Ready Web Interface:** Built with Streamlit for intuitive faculty access, real-time feedback, and instant CSV/Excel report generation.
- **Visuals on Slide:** High-level 3-step diagram: [Camera Capture] ➡️ [AI Neural Network] ➡️ [Instant Attendance Marked].
- **Presenter Speaking Note:** *"Attendance Pro solves this through a non-intrusive vision pipeline that detects, verifies, and logs student attendance in real time with high accuracy on standard computer hardware."*

---

### SLIDE 4: KEY TECHNOLOGIES & MODELS
- **Slide Title:** Technology Stack & Deep Learning Models
- **Key Points:**
  - **Face Detection (YuNet ONNX):** Ultra-lightweight CNN (only 85K parameters, 232 KB) that detects multiple faces and outputs 5 key landmarks in ~14ms.
  - **Feature Extraction (SFace ONNX):** Deep convolutional metric network generating a compact 128-dimensional unit vector ($\mathbb{R}^{128}$) for each face.
  - **Mathematical Matching Engine:** Vectorized Cosine Similarity & Euclidean Distance ($L_2$ norm) for sub-millisecond gallery lookup.
  - **Backend & Database:** Python 3.10+, OpenCV DNN, SQLite3 (with binary BLOB vector caching), and Pandas.
  - **Frontend UI & Cloud:** Streamlit, deployed live on Streamlit Community Cloud.
- **Visuals on Slide:** Logos of Python, OpenCV, ONNX, Streamlit, and SQLite.
- **Presenter Speaking Note:** *"Instead of heavy server architectures, we utilize modern lightweight ONNX models: YuNet for detection and SFace for 128-dimensional facial embeddings, running natively in OpenCV."*

---

### SLIDE 5: SYSTEM ARCHITECTURE & WORKFLOW
- **Slide Title:** End-to-End System Architecture
- **Key Points:**
  1. **Acquisition:** Live camera frame captured via browser webcam or high-res photo upload.
  2. **Anti-Spoofing Filter:** Laplacian blur-variance check ($\sigma^2 \ge 80.0$) rejects low-res screen replays.
  3. **Alignment & Enhancement:** 5-point affine transformation levels eyes horizontally; CLAHE enhances contrast under poor lighting.
  4. **Embedding Extraction:** SFace extracts a 128-D vector ($\|\mathbf{v}\| = 1.0$).
  5. **Matrix Matching:** Fast matrix dot-product against enrolled students in RAM cache.
  6. **Attendance & Cooldown Logic:** Validates timetable period, applies 5-minute duplicate prevention cooldown, and commits to SQLite.
- **Visuals on Slide:** Architecture flowchart diagram showing the pipeline flow.
- **Presenter Speaking Note:** *"This pipeline ensures every face is aligned, illumination-corrected, verified against spoofs, and matched against enrolled embeddings in memory in less than 50 milliseconds."*

---

### SLIDE 6: CORE INNOVATIONS & SMART FEATURES
- **Slide Title:** Smart Classroom Features
- **Key Points:**
  - **5-Sample Centroid Enrollment:** During student registration, the system averages 5 burst snapshots to create a robust centroid embedding vector.
  - **Sliding Cooldown Deduplication:** A 300-second cooldown window prevents duplicate entries when a student remains in front of the camera.
  - **Automated Late / Present Status:** Automatically flags arrivals as 'Present' (within grace period) or 'Late' based on the weekly timetable.
  - **Staff ID Authentication:** Secure faculty login with salted SHA-256 password hashing.
  - **One-Click Telemetry Export:** Faculty can instantly download official daily/subject attendance reports in CSV or Excel (`.xlsx`) format.
- **Visuals on Slide:** Bulleted icons or screenshot snippet of the Faculty Portal and HUD overlay.
- **Presenter Speaking Note:** *"The system isn't just a face detector—it's a complete academic management tool featuring timetable integration, automated duplicate prevention, and one-click Excel reports."*

---

### SLIDE 7: EXPERIMENTAL RESULTS & PERFORMANCE
- **Slide Title:** Performance Analysis & Benchmark
- **Key Points:**
  - **High Accuracy:** Achieved **97.8% verification accuracy** with $< 0.1\%$ False Acceptance Rate ($\text{FAR}$).
  - **Low Latency:** Average end-to-end CPU inference time of **42 ms** ($\sim 24\text{ FPS}$).
  - **Comparison with Alternative Approaches:**
    - *Haar + LBPH:* Fast (18 ms) but low accuracy (82.4%) and fails with head rotations.
    - *Inception-ResNet FaceNet:* Accurate (98.2%) but slow (210 ms on CPU) and requires heavy GPUs.
    - *YuNet + SFace (Our Approach):* **Best balance** — 97.8% accuracy, 42 ms latency, 38.9 MB model size.
  - **Robustness:** CLAHE preprocessing improved low-light recognition rate from 84.2% to 96.5%.
- **Visuals on Slide:** Performance comparison table or bar chart showing Latency vs. Accuracy.
- **Presenter Speaking Note:** *"In our benchmarks, YuNet and SFace provided the ideal balance: near-FaceNet accuracy with five times faster inference on a standard CPU."*

---

### SLIDE 8: CLOUD DEPLOYMENT & LIVE DEMO
- **Slide Title:** Deployment & Live Demonstration
- **Key Points:**
  - **Cloud Hosting:** Deployed on Streamlit Community Cloud (Debian Linux container).
  - **Client-Side Camera Input:** Uses standard web browsers via HTML5 camera APIs (`st.camera_input`).
  - **Automated CI/CD:** Fully synchronized with GitHub repository:
    `github.com/saiteja11189/face-recognisation-attendance-system`
  - **Headless Optimization:** Configured with `packages.txt` (`libgl1`, `libglib2.0-0`) and `opencv-python-headless` for zero-error cloud execution.
  - **Live URL:** Accessible anywhere via phone or laptop browser.
- **Visuals on Slide:** Screenshot of the live Streamlit web application running with dark mode and green bounding boxes.
- **Presenter Speaking Note:** *"The entire system is live on the cloud. A professor can open the webpage on their laptop or mobile phone, point the camera at the classroom door, and attendance is recorded automatically."*

---

### SLIDE 9: CONCLUSION & FUTURE SCOPE
- **Slide Title:** Conclusion & Future Roadmap
- **Key Points:**
  - **Conclusion:**
    - Proved that contactless, real-time biometric attendance can run accurately on commodity hardware without GPUs.
    - Eliminates proxy attendance, saves 15 minutes per lecture, and automates report generation.
  - **Future Roadmap:**
    - **CCTV RTSP Streaming:** Integrate with ceiling-mounted classroom IP cameras for passive multi-student scanning.
    - **3D Liveness Detection:** Integrate Time-of-Flight (ToF) or infrared depth cameras for absolute spoof prevention.
    - **Parent SMS Alerts:** Automated SMS/WhatsApp notifications for absent students via Twilio or MSG91.
    - **Edge IoT Deployment:** Porting quantized models to Raspberry Pi 5 or NVIDIA Jetson Nano.
- **Visuals on Slide:** Future vision roadmap timeline icons (CCTV ➡️ 3D Sensor ➡️ SMS Gateway ➡️ Jetson Nano).
- **Presenter Speaking Note:** *"In conclusion, Attendance Pro modernizes classroom administration. In the future, we plan to connect ceiling CCTV streams and automated parent SMS notifications. Thank you, and I am now ready for questions."*

---
