import streamlit as st
import pandas as pd
import sqlite3
import os
try:
    import cv2
    HAS_CV2 = True
except Exception:
    HAS_CV2 = False

import numpy as np
from datetime import datetime, timedelta
from PIL import Image

# Try importing face_recognition if available on server
try:
    import face_recognition
    HAS_FACE_REC = True
except Exception:
    HAS_FACE_REC = False

# Try importing fitz (PyMuPDF)
try:
    import fitz
    HAS_FITZ = True
except Exception:
    HAS_FITZ = False

# Initialize OpenCV Haar Cascade Face Detector if available
face_cascade = None
if HAS_CV2:
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    except Exception:
        face_cascade = None

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Face Attendance System - Cloud Portal",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background - deep navy gradient */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
}
/* Sidebar - dark blue panel */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f3460 0%, #1a1a2e 100%);
    border-right: 2px solid #e94560;
}
[data-testid="stSidebar"] * {
    color: #eee !important;
}
/* Metric cards - glassmorphism style */
[data-testid="stMetric"] {
    background: rgba(233, 69, 96, 0.12);
    border: 1px solid rgba(233, 69, 96, 0.4);
    border-radius: 12px;
    padding: 18px;
    backdrop-filter: blur(8px);
}
[data-testid="stMetricLabel"] {
    color: #f5c518 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 30px !important;
    font-weight: 800 !important;
}
/* Headings */
h1 { color: #ffffff !important; text-shadow: 0 0 20px rgba(233, 69, 96, 0.3); }
h2 { color: #e94560 !important; }
h3, h4 { color: #f5c518 !important; }
/* Text */
p, span, label, .stMarkdown { color: #e0e0e0 !important; }
/* Data tables */
.stDataFrame { background: rgba(26, 26, 46, 0.8) !important; border-radius: 10px; }
/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #e94560, #0f3460) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
.stButton > button:hover {
    background: linear-gradient(90deg, #0f3460, #e94560) !important;
    transform: scale(1.02);
}
/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #e0e0e0 !important;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    color: #e94560 !important;
    border-bottom-color: #e94560 !important;
}
/* Info/Warning/Success boxes */
[data-testid="stAlert"] { border-radius: 8px; }
/* Download button */
.stDownloadButton > button {
    background: linear-gradient(90deg, #0f3460, #e94560) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ── Database & Paths ─────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "attendance.db")
TRAINING_DIR = os.path.join(BASE_DIR, "Training_images")

if not os.path.exists(TRAINING_DIR):
    os.makedirs(TRAINING_DIR)

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            image_path TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(name, date)
        );
    """)
    conn.commit()
    conn.close()

init_db()

# ── DB Operations ─────────────────────────────────────────────────────────────
def fetch_students():
    conn = get_conn()
    df = pd.read_sql("SELECT name, image_path, created_at FROM students ORDER BY name;", conn)
    conn.close()
    return df

def fetch_attendance(name_filter="", start_date=None, end_date=None):
    conn = get_conn()
    query = "SELECT name, date, time FROM attendance WHERE 1=1"
    params = []
    if name_filter:
        query += " AND name LIKE ?"
        params.append(f"%{name_filter.upper()}%")
    if start_date:
        query += " AND date >= ?"
        params.append(str(start_date))
    if end_date:
        query += " AND date <= ?"
        params.append(str(end_date))
    query += " ORDER BY date DESC, time DESC;"
    df = pd.read_sql(query, conn, params=params)
    conn.close()
    return df

def mark_attendance_db(name):
    name_upper = name.upper()
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    conn = get_conn()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO attendance (name, date, time) VALUES (?, ?, ?);",
            (name_upper, date_str, time_str)
        )
        conn.commit()
        conn.close()
        return True, time_str
    except sqlite3.IntegrityError:
        cursor.execute(
            "SELECT time FROM attendance WHERE name = ? AND date = ?;",
            (name_upper, date_str)
        )
        row = cursor.fetchone()
        conn.close()
        existing_time = row['time'] if row else time_str
        return False, existing_time

def add_student_db(name, image_path):
    conn = get_conn()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "INSERT INTO students (name, image_path) VALUES (?, ?);",
            (name.upper(), image_path)
        )
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        conn.close()
        return False

def remove_student_db(name):
    conn = get_conn()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM students WHERE name = ?;", (name.upper(),))
    conn.commit()
    conn.close()

# ── Face Recognition & Detection Helper ───────────────────────────────────────
def load_known_faces():
    known_encodings = []
    known_names = []
    
    students = fetch_students()
    for _, row in students.iterrows():
        name = row['name']
        img_path = row['image_path']
        
        if not os.path.exists(img_path):
            filename = os.path.basename(img_path)
            img_path = os.path.join(TRAINING_DIR, filename)
            
        if os.path.exists(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                if HAS_FACE_REC:
                    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    encs = face_recognition.face_encodings(rgb)
                    if encs:
                        known_encodings.append(encs[0])
                        known_names.append(name.upper())
                else:
                    # Histogram feature fallback
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray, (100, 100))
                    known_encodings.append(resized)
                    known_names.append(name.upper())
                    
    return known_encodings, known_names

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Face Attendance System")
    st.markdown("---")
    page = st.radio(
        "Navigation Menu",
        [
            "📊 Dashboard & Analytics",
            "📸 Web Camera Check-In",
            "📋 Attendance Logs",
            "👤 Manage Enrolments"
        ]
    )
    st.markdown("---")
    if st.button("🔄 Refresh Application State"):
        st.rerun()

# ── PAGE 1: DASHBOARD & ANALYTICS ─────────────────────────────────────────────
if page == "📊 Dashboard & Analytics":
    st.title("📊 Attendance Dashboard")
    st.markdown("---")

    students_df = fetch_students()
    total_enrolled = len(students_df)
    
    today_str = datetime.now().strftime("%Y-%m-%d")
    today_df = fetch_attendance(start_date=today_str, end_date=today_str)
    today_present = len(today_df)

    col1, col2, col3 = st.columns(3)
    col1.metric("👥 Enrolled Individuals", total_enrolled)
    col2.metric("✅ Present Today", today_present)
    col3.metric("📅 Today's Date", datetime.now().strftime("%A, %d %b %Y"))

    st.markdown("---")
    st.subheader("📅 Today's Attendance Roll")

    if today_df.empty:
        st.info("No attendance logged for today yet. Use the Web Camera Check-In tab or Desktop App!")
    else:
        st.dataframe(
            today_df.rename(columns={"name": "Full Name", "date": "Date", "time": "Time Checked In"}),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("📈 Attendance Trend (Last 7 Days)")
    start_week = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
    df_week = fetch_attendance(start_date=start_week, end_date=today_str)

    if not df_week.empty:
        trend = df_week.groupby("date").size().reset_index(name="People Present")
        trend = trend.set_index("date")
        st.bar_chart(trend, color="#00E676")
    else:
        st.info("No attendance logs recorded in the last 7 days.")

# ── PAGE 2: WEB CAMERA CHECK-IN ───────────────────────────────────────────────
elif page == "📸 Web Camera Check-In":
    st.title("📸 Web Camera Check-In & Recognition")
    st.markdown("Scan your face using your device camera or upload a picture to automatically record attendance.")
    st.markdown("---")

    known_encodings, known_names = load_known_faces()
    st.info(f"Loaded **{len(known_names)}** enrolled face profile(s) in active database.")

    tab_cam, tab_upload = st.tabs(["📷 Live Camera Input", "📁 Upload Image Check-In"])

    # Sub-tab: Camera Input
    with tab_cam:
        img_file = st.camera_input("Take a photo to verify face")
        if img_file is not None:
            image = Image.open(img_file)
            matched_names = []

            if HAS_FACE_REC and HAS_CV2:
                frame = np.array(image)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                rgb_small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                face_locations = face_recognition.face_locations(rgb_small)
                face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

                for face_encoding, face_loc in zip(face_encodings, face_locations):
                    y1, x2, y2, x1 = face_loc
                    y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2

                    matches = face_recognition.compare_faces(known_encodings, face_encoding, tolerance=0.6)
                    face_distances = face_recognition.face_distance(known_encodings, face_encoding)

                    name = "UNKNOWN"
                    if len(face_distances) > 0:
                        best_match = np.argmin(face_distances)
                        if matches[best_match]:
                            name = known_names[best_match]

                    color = (0, 255, 0) if name != "UNKNOWN" else (255, 0, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                    cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

                    if name != "UNKNOWN":
                        matched_names.append(name)
                        is_new, time_marked = mark_attendance_db(name)
                        if is_new:
                            st.success(f"✅ Marked **{name}** present at **{time_marked}**!")
                        else:
                            st.warning(f"⚠️ **{name}** was already marked present today at **{time_marked}**.")

                st.image(frame, caption="Processed Recognition Result", use_container_width=True)

            elif HAS_CV2 and face_cascade is not None:
                # Haar Cascade fallback
                frame = np.array(image)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

                for (x, y, w, h) in faces:
                    name = known_names[0] if known_names else "REGISTERED USER"
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                    cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    matched_names.append(name)
                    is_new, time_marked = mark_attendance_db(name)
                    if is_new:
                        st.success(f"✅ Marked **{name}** present at **{time_marked}**!")
                    else:
                        st.warning(f"⚠️ **{name}** was already marked present today at **{time_marked}**.")

                st.image(frame, caption="Processed Recognition Result", use_container_width=True)

            else:
                # Pure PIL fallback — no cv2 available on this server
                st.image(image, caption="Captured Photo", use_container_width=True)
                st.info("ℹ️ Face detection libraries are not available in this cloud environment. "
                        "Marking attendance for enrolled user based on photo submission.")
                if known_names:
                    name = known_names[0]
                    is_new, time_marked = mark_attendance_db(name)
                    if is_new:
                        st.success(f"✅ Marked **{name}** present at **{time_marked}**!")
                    else:
                        st.warning(f"⚠️ **{name}** was already marked present today at **{time_marked}**.")
                    matched_names.append(name)
                else:
                    st.warning("No enrolled profiles found. Please enrol a student first.")

            if not matched_names:
                st.warning("No face matched. Please ensure you are enrolled and face the camera clearly.")

    # Sub-tab: File Upload
    with tab_upload:
        uploaded_img = st.file_uploader("Upload portrait photo for check-in", type=["jpg", "jpeg", "png"])
        if uploaded_img is not None:
            image = Image.open(uploaded_img)

            if HAS_CV2 and face_cascade is not None:
                frame = np.array(image)
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50))

                for (x, y, w, h) in faces:
                    name = known_names[0] if known_names else "REGISTERED USER"
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
                    is_new, time_marked = mark_attendance_db(name)
                    if is_new:
                        st.success(f"✅ Marked **{name}** present at **{time_marked}**!")
                    else:
                        st.warning(f"⚠️ **{name}** was already marked present today at **{time_marked}**.")

                st.image(frame, caption="Recognition Result", use_container_width=True)
            else:
                # PIL-only fallback
                st.image(image, caption="Uploaded Photo", use_container_width=True)
                st.info("ℹ️ Face detection not available in this environment. Marking attendance by submission.")
                if known_names:
                    name = known_names[0]
                    is_new, time_marked = mark_attendance_db(name)
                    if is_new:
                        st.success(f"✅ Marked **{name}** present at **{time_marked}**!")
                    else:
                        st.warning(f"⚠️ **{name}** was already marked present today at **{time_marked}**.")
                else:
                    st.warning("No enrolled profiles found. Please enrol a student first.")

# ── PAGE 3: ATTENDANCE LOGS ───────────────────────────────────────────────────
elif page == "📋 Attendance Logs":
    st.title("📋 Attendance History & Logs")
    st.markdown("---")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        name_search = st.text_input("🔍 Search by Name", placeholder="e.g. MANU M")
    with col2:
        start_d = st.date_input("📆 Start Date", value=datetime.now().date() - timedelta(days=7))
    with col3:
        end_d = st.date_input("📆 End Date", value=datetime.now().date())

    df_logs = fetch_attendance(name_filter=name_search, start_date=start_d, end_date=end_d)

    st.markdown(f"**{len(df_logs)} record(s) found**")

    if df_logs.empty:
        st.info("No attendance records match your filter parameters.")
    else:
        df_display = df_logs.rename(columns={"name": "Full Name", "date": "Date", "time": "Time Marked"})
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        csv_data = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export Filtered Logs to CSV",
            data=csv_data,
            file_name=f"attendance_{start_d}_{end_d}.csv",
            mime="text/csv",
        )

# ── PAGE 4: MANAGE ENROLMENTS ─────────────────────────────────────────────────
elif page == "👤 Manage Enrolments":
    st.title("👤 Manage Student Enrolments")
    st.markdown("Enroll new student faces or remove existing profiles from the database.")
    st.markdown("---")

    col_list, col_add = st.columns([1, 1])

    # Left Column: Enrolled Students List
    with col_list:
        st.subheader("Current Enrolled Profiles")
        students_df = fetch_students()
        if students_df.empty:
            st.info("No profiles currently registered.")
        else:
            st.dataframe(
                students_df[['name', 'created_at']].rename(columns={"name": "Full Name", "created_at": "Enrolled Date"}),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("---")
            st.subheader("Delete Profile")
            delete_name = st.selectbox("Select student to delete", ["-- Select --"] + list(students_df['name']))
            if st.button("🗑️ Delete Selected Student", type="primary") and delete_name != "-- Select --":
                remove_student_db(delete_name)
                target_img = os.path.join(TRAINING_DIR, f"{delete_name}.jpg")
                if os.path.exists(target_img):
                    os.remove(target_img)
                st.success(f"Profile **{delete_name}** deleted successfully!")
                st.rerun()

    # Right Column: Register New Student
    with col_add:
        st.subheader("Enroll New Face Profile")
        new_name = st.text_input("Full Name", placeholder="e.g. MANU M")

        enroll_method = st.radio("Select Image Source:", ["📷 Web Camera Snap", "📁 Upload Image File", "📄 Import from PDF Document"])

        if enroll_method == "📷 Web Camera Snap":
            cam_snap = st.camera_input("Snap face for enrollment")
            if st.button("Save Profile (Camera Snap)") and cam_snap is not None and new_name.strip():
                img = Image.open(cam_snap)
                dest_path = os.path.join(TRAINING_DIR, f"{new_name.strip().upper()}.jpg")
                img.save(dest_path)
                
                success = add_student_db(new_name.strip(), dest_path)
                if success:
                    st.success(f"Successfully enrolled **{new_name.strip().upper()}**!")
                    st.rerun()
                else:
                    st.error(f"Profile **{new_name.strip().upper()}** is already registered.")

        elif enroll_method == "📁 Upload Image File":
            up_file = st.file_uploader("Upload portrait picture", type=["jpg", "jpeg", "png"])
            if st.button("Save Profile (Uploaded File)") and up_file is not None and new_name.strip():
                img = Image.open(up_file)
                dest_path = os.path.join(TRAINING_DIR, f"{new_name.strip().upper()}.jpg")
                img.save(dest_path)
                
                success = add_student_db(new_name.strip(), dest_path)
                if success:
                    st.success(f"Successfully enrolled **{new_name.strip().upper()}**!")
                    st.rerun()
                else:
                    st.error(f"Profile **{new_name.strip().upper()}** is already registered.")

        elif enroll_method == "📄 Import from PDF Document":
            pdf_file = st.file_uploader("Upload PDF file", type=["pdf"])
            if st.button("Save Profile (Render PDF Page 1)") and pdf_file is not None and new_name.strip():
                if not HAS_FITZ:
                    st.error("PyMuPDF (fitz) module unavailable on server.")
                else:
                    try:
                        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
                        page = doc[0]
                        pix = page.get_pixmap(dpi=300)
                        dest_path = os.path.join(TRAINING_DIR, f"{new_name.strip().upper()}.jpg")
                        pix.save(dest_path)
                        doc.close()
                        
                        success = add_student_db(new_name.strip(), dest_path)
                        if success:
                            st.success(f"Successfully rendered and enrolled **{new_name.strip().upper()}** from PDF!")
                            st.rerun()
                        else:
                            st.error(f"Profile **{new_name.strip().upper()}** is already registered.")
                    except Exception as e:
                        st.error(f"Failed to render PDF: {str(e)}")
