import streamlit as st
import pandas as pd
import sqlite3
import os
from datetime import datetime, timedelta

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Face Attendance Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Global dark background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
}
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #30363d;
}
[data-testid="stMetric"] {
    background: #1c2128;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 16px;
}
[data-testid="stMetricLabel"] {
    color: #8b949e !important;
    font-size: 13px !important;
}
[data-testid="stMetricValue"] {
    color: #c9d1d9 !important;
    font-size: 28px !important;
    font-weight: 700 !important;
}
[data-testid="stMetricDelta"] {
    color: #3fb950 !important;
}
h1 { color: #c9d1d9 !important; }
h2, h3, h4 { color: #8b949e !important; }
.stDataFrame { background: #1c2128 !important; }
</style>
""", unsafe_allow_html=True)

# ── Database helpers ──────────────────────────────────────────────────────────
DB_PATH = os.path.join(os.path.dirname(__file__), "attendance.db")

def get_conn():
    if not os.path.exists(DB_PATH):
        return None
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def ensure_db():
    """Initialize the DB if it doesn't exist (for cloud demo)."""
    conn = sqlite3.connect(DB_PATH)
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

def fetch_students():
    conn = get_conn()
    if not conn:
        return pd.DataFrame(columns=["name", "created_at"])
    df = pd.read_sql("SELECT name, created_at FROM students ORDER BY name;", conn)
    conn.close()
    return df

def fetch_attendance(name_filter="", start_date=None, end_date=None):
    conn = get_conn()
    if not conn:
        return pd.DataFrame(columns=["name", "date", "time"])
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

def fetch_today_count():
    conn = get_conn()
    if not conn:
        return 0
    today = datetime.now().strftime("%Y-%m-%d")
    row = conn.execute(
        "SELECT COUNT(*) as cnt FROM attendance WHERE date = ?;", (today,)
    ).fetchone()
    conn.close()
    return row["cnt"] if row else 0

def fetch_student_count():
    conn = get_conn()
    if not conn:
        return 0
    row = conn.execute("SELECT COUNT(*) as cnt FROM students;").fetchone()
    conn.close()
    return row["cnt"] if row else 0

# ── Ensure DB exists ──────────────────────────────────────────────────────────
ensure_db()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Face Attendance")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Dashboard", "📋 Attendance Logs", "👤 Enrolled Students"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e'>Local webcam marks attendance.<br>"
        "This dashboard displays live data.</small>",
        unsafe_allow_html=True,
    )
    if st.button("🔄 Refresh Data"):
        st.rerun()

# ── Page: Dashboard ───────────────────────────────────────────────────────────
if page == "📊 Dashboard":
    st.title("📊 Attendance Dashboard")
    st.markdown("---")

    total_students = fetch_student_count()
    today_present = fetch_today_count()
    today_str = datetime.now().strftime("%A, %d %B %Y")

    col1, col2, col3 = st.columns(3)
    col1.metric("👥 Total Enrolled", total_students)
    col2.metric("✅ Present Today", today_present)
    col3.metric("📅 Today's Date", today_str)

    st.markdown("---")
    st.subheader("📅 Today's Attendance")
    today = datetime.now().strftime("%Y-%m-%d")
    df_today = fetch_attendance(start_date=today, end_date=today)

    if df_today.empty:
        st.info("No attendance has been logged today yet.")
    else:
        st.dataframe(
            df_today.rename(columns={"name": "Name", "date": "Date", "time": "Time"}),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("---")
    st.subheader("📈 Attendance Trend (Last 7 Days)")
    start_week = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
    df_week = fetch_attendance(start_date=start_week, end_date=today)

    if not df_week.empty:
        trend = df_week.groupby("date").size().reset_index(name="count")
        trend = trend.rename(columns={"date": "Date", "count": "People Present"})
        trend = trend.set_index("Date")
        st.bar_chart(trend, color="#3fb950")
    else:
        st.info("No attendance data in the last 7 days.")

# ── Page: Attendance Logs ─────────────────────────────────────────────────────
elif page == "📋 Attendance Logs":
    st.title("📋 Attendance Logs")
    st.markdown("---")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        name_filter = st.text_input("🔍 Search by name", placeholder="e.g. Manu M")
    with col2:
        start_date = st.date_input("📆 From", value=datetime.now().date() - timedelta(days=7))
    with col3:
        end_date = st.date_input("📆 To", value=datetime.now().date())

    df = fetch_attendance(name_filter=name_filter, start_date=start_date, end_date=end_date)

    st.markdown(f"**{len(df)} record(s) found**")

    if df.empty:
        st.info("No attendance records matched your filters.")
    else:
        df_display = df.rename(columns={"name": "Name", "date": "Date", "time": "Time Marked"})
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        # CSV Export
        csv = df_display.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Export to CSV",
            data=csv,
            file_name=f"attendance_{start_date}_{end_date}.csv",
            mime="text/csv",
        )

# ── Page: Enrolled Students ───────────────────────────────────────────────────
elif page == "👤 Enrolled Students":
    st.title("👤 Enrolled Students")
    st.markdown("---")

    df_students = fetch_students()

    if df_students.empty:
        st.info("No students currently enrolled. Enroll students using the Desktop App.")
    else:
        st.markdown(f"**{len(df_students)} student(s) enrolled**")
        df_students_display = df_students.rename(
            columns={"name": "Full Name", "created_at": "Date Enrolled"}
        )
        st.dataframe(df_students_display, use_container_width=True, hide_index=True)
