import os
import sys
import cv2
import fitz  # PyMuPDF
import numpy as np
from datetime import datetime

from PySide6.QtCore import QThread, Signal, Slot, Qt, QDate
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QDateEdit, QFormLayout, QGroupBox, QHeaderView,
    QSplitter, QProgressBar
)
from PySide6.QtGui import QImage, QPixmap, QFont, QColor

from db_manager import (
    init_db, add_student, remove_student, get_students,
    mark_attendance, get_attendance_history
)
from face_recognizer import FaceRecognizer, TRAINING_DIR

# Define Stylesheet for Dark Theme
DARK_STYLESHEET = """
QMainWindow {
    background-color: #121212;
}
QWidget {
    background-color: #121212;
    color: #E0E0E0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}
QTabWidget::pane {
    border: 1px solid #2C2C2C;
    background-color: #1E1E1E;
    border-radius: 8px;
}
QTabBar::tab {
    background-color: #1A1A1A;
    border: 1px solid #2C2C2C;
    border-bottom: none;
    padding: 10px 20px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    margin-right: 2px;
}
QTabBar::tab:selected, QTabBar::tab:hover {
    background-color: #1E1E1E;
    color: #00E676;
    border-bottom: 2px solid #00E676;
}
QGroupBox {
    border: 1px solid #2C2C2C;
    border-radius: 8px;
    margin-top: 12px;
    font-weight: bold;
    padding-top: 15px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 15px;
    padding: 0 5px;
    color: #00E676;
}
QPushButton {
    background-color: #2E2E2E;
    border: 1px solid #3E3E3E;
    border-radius: 6px;
    padding: 8px 16px;
    color: #E0E0E0;
    font-weight: bold;
}
QPushButton:hover {
    background-color: #3E3E3E;
    border: 1px solid #5E5E5E;
}
QPushButton:pressed {
    background-color: #1E1E1E;
}
QPushButton#btn_primary {
    background-color: #008148;
    border: 1px solid #00A859;
}
QPushButton#btn_primary:hover {
    background-color: #00A859;
}
QPushButton#btn_danger {
    background-color: #8C0000;
    border: 1px solid #B80000;
}
QPushButton#btn_danger:hover {
    background-color: #B80000;
}
QLineEdit, QComboBox, QDateEdit {
    background-color: #1E1E1E;
    border: 1px solid #2C2C2C;
    border-radius: 6px;
    padding: 6px 10px;
    color: #E0E0E0;
}
QLineEdit:focus, QComboBox:focus, QDateEdit:focus {
    border: 1px solid #00E676;
}
QTableWidget {
    background-color: #1E1E1E;
    border: 1px solid #2C2C2C;
    gridline-color: #2C2C2C;
    border-radius: 6px;
}
QTableWidget::item {
    padding: 8px;
}
QTableWidget::item:selected {
    background-color: #2C2C2C;
    color: #00E676;
}
QHeaderView::section {
    background-color: #252525;
    color: #E0E0E0;
    padding: 6px;
    border: 1px solid #1C1C1C;
    font-weight: bold;
}
QScrollBar:vertical {
    border: none;
    background: #121212;
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #2E2E2E;
    min-height: 20px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #3E3E3E;
}
"""

class VideoThread(QThread):
    frame_ready = Signal(np.ndarray)
    face_detected = Signal(str)
    error_message = Signal(str)

    def __init__(self, recognizer):
        super().__init__()
        self.recognizer = recognizer
        self.running = False
        self.source = "webcam"  # "webcam" or "screen"
        self.cap = None
        self.last_frame = None

    def run(self):
        self.running = True
        
        while self.running:
            frame = None
            if self.source == "webcam":
                if self.cap is None or not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_ANY)
                    if not self.cap.isOpened():
                        self.error_message.emit("Could not open Webcam. Falling back to Screen Capture.")
                        self.source = "screen"
                        continue
                
                success, frame = self.cap.read()
                if not success:
                    # Webcam read failed
                    QThread.msleep(30)
                    continue
            else:
                # Screen capture mode
                from PIL import ImageGrab
                # Match coordinate bounds in original main.py: bbox=(300, 300, 990, 830)
                cap_scr = np.array(ImageGrab.grab(bbox=(300, 300, 990, 830)))
                frame = cv2.cvtColor(cap_scr, cv2.COLOR_RGB2BGR)
                
            if frame is not None:
                self.last_frame = frame.copy()
                
                # Resize for faster processing (0.5x scale for optimal detection accuracy)
                imgS = cv2.resize(frame, (0, 0), None, 0.5, 0.5)
                imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
                
                # Face detection & recognition
                face_locations = self.recognizer.get_face_locations(imgS)
                face_encodings = self.recognizer.get_face_encodings(imgS, face_locations)
                
                for face_encoding, face_loc in zip(face_encodings, face_locations):
                    name = self.recognizer.recognize_face(face_encoding)
                    
                    # Scale coordinates back to original size (2x for 0.5 scale)
                    y1, x2, y2, x1 = face_loc
                    y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2
                    
                    if name:
                        # Recognized
                        color = (0, 255, 0)  # Green
                        self.face_detected.emit(name)
                        label_name = name
                    else:
                        # Unknown
                        color = (0, 0, 255)  # Red
                        label_name = "UNKNOWN"
                    
                    # Draw boundary rectangle
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.rectangle(frame, (x1, y2 - 35), (x2, y2), color, cv2.FILLED)
                    cv2.putText(frame, label_name, (x1 + 6, y2 - 6),
                                cv2.FONT_HERSHEY_COMPLEX, 0.8, (255, 255, 255), 2)
                
                self.frame_ready.emit(frame)
            
            # Control frame rate (approx 30fps)
            QThread.msleep(30)

        # Cleanup
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def stop(self):
        self.running = False
        self.wait()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Face Recognition Attendance System")
        self.resize(1100, 750)
        self.setStyleSheet(DARK_STYLESHEET)
        
        # Initialize Database and Face Recognizer
        init_db()
        self.recognizer = FaceRecognizer()
        
        # Initialize camera thread
        self.video_thread = VideoThread(self.recognizer)
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.face_detected.connect(self.on_face_recognized)
        self.video_thread.error_message.connect(self.show_thread_error)
        
        # Build UI
        self.setup_ui()
        self.load_students_table()
        self.load_attendance_history()
        self.update_stats()

    def setup_ui(self):
        # Tabs container
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        # Initialize tab pages
        self.tab_dashboard = QWidget()
        self.tab_history = QWidget()
        self.tab_enrollment = QWidget()
        
        self.tabs.addTab(self.tab_dashboard, "Dashboard")
        self.tabs.addTab(self.tab_history, "Attendance History")
        self.tabs.addTab(self.tab_enrollment, "Manage Enrolments")
        
        self.setup_dashboard_tab()
        self.setup_history_tab()
        self.setup_enrollment_tab()

    # --- TAB 1: DASHBOARD ---
    def setup_dashboard_tab(self):
        layout = QHBoxLayout(self.tab_dashboard)
        
        # Left pane: Camera feed view
        left_layout = QVBoxLayout()
        
        self.lbl_video = QLabel("Camera Feed Stopped")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setStyleSheet("background-color: #0F0F0F; border: 2px solid #2C2C2C; border-radius: 8px;")
        self.lbl_video.setMinimumSize(640, 480)
        left_layout.addWidget(self.lbl_video, 1)
        
        # Camera controls
        controls_group = QGroupBox("Camera Controls")
        controls_layout = QHBoxLayout(controls_group)
        
        self.btn_toggle_feed = QPushButton("Start Video Feed")
        self.btn_toggle_feed.setObjectName("btn_primary")
        self.btn_toggle_feed.clicked.connect(self.toggle_feed)
        controls_layout.addWidget(self.btn_toggle_feed)
        
        controls_layout.addWidget(QLabel("Source:"))
        self.combo_source = QComboBox()
        self.combo_source.addItems(["Webcam Feed", "Screen Capture (BBox)"])
        self.combo_source.currentIndexChanged.connect(self.on_source_changed)
        controls_layout.addWidget(self.combo_source)
        
        left_layout.addWidget(controls_group)
        layout.addLayout(left_layout, 2)
        
        # Right pane: Stats & logs panel
        right_layout = QVBoxLayout()
        
        # Stats panel
        stats_group = QGroupBox("System Statistics")
        stats_form = QFormLayout(stats_group)
        
        self.lbl_stat_enrolled = QLabel("0")
        self.lbl_stat_enrolled.setStyleSheet("font-size: 20px; font-weight: bold; color: #2196F3;")
        stats_form.addRow("Registered Faces:", self.lbl_stat_enrolled)
        
        self.lbl_stat_present = QLabel("0")
        self.lbl_stat_present.setStyleSheet("font-size: 20px; font-weight: bold; color: #00E676;")
        stats_form.addRow("Attendance Logged Today:", self.lbl_stat_present)
        
        self.lbl_last_recognized = QLabel("None")
        self.lbl_last_recognized.setStyleSheet("font-size: 16px; font-weight: bold; color: #FF9800;")
        stats_form.addRow("Last Person Spotted:", self.lbl_last_recognized)
        
        right_layout.addWidget(stats_group)
        
        # Current session attendance table
        session_group = QGroupBox("Today's Present Roll")
        session_layout = QVBoxLayout(session_group)
        
        self.table_today = QTableWidget(0, 2)
        self.table_today.setHorizontalHeaderLabels(["Name", "Time Checked In"])
        self.table_today.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        session_layout.addWidget(self.table_today)
        
        right_layout.addWidget(session_group, 1)
        layout.addLayout(right_layout, 1)

    # --- TAB 2: ATTENDANCE HISTORY ---
    def setup_history_tab(self):
        layout = QVBoxLayout(self.tab_history)
        
        # Filters bar
        filter_group = QGroupBox("Search & Filters")
        filter_layout = QHBoxLayout(filter_group)
        
        filter_layout.addWidget(QLabel("Name Search:"))
        self.txt_search_name = QLineEdit()
        self.txt_search_name.setPlaceholderText("Search name...")
        self.txt_search_name.textChanged.connect(self.load_attendance_history)
        filter_layout.addWidget(self.txt_search_name)
        
        filter_layout.addWidget(QLabel("Start Date:"))
        self.date_start = QDateEdit()
        self.date_start.setCalendarPopup(True)
        self.date_start.setDate(QDate.currentDate().addDays(-7))
        self.date_start.dateChanged.connect(self.load_attendance_history)
        filter_layout.addWidget(self.date_start)
        
        filter_layout.addWidget(QLabel("End Date:"))
        self.date_end = QDateEdit()
        self.date_end.setCalendarPopup(True)
        self.date_end.setDate(QDate.currentDate())
        self.date_end.dateChanged.connect(self.load_attendance_history)
        filter_layout.addWidget(self.date_end)
        
        self.btn_reset_filters = QPushButton("Clear Filters")
        self.btn_reset_filters.clicked.connect(self.reset_history_filters)
        filter_layout.addWidget(self.btn_reset_filters)
        
        layout.addWidget(filter_group)
        
        # History Table
        self.table_history = QTableWidget(0, 3)
        self.table_history.setHorizontalHeaderLabels(["Name", "Date Logged", "Time Logged"])
        self.table_history.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        layout.addWidget(self.table_history)
        
        # Actions bar
        actions_layout = QHBoxLayout()
        self.btn_export_csv = QPushButton("Export Log to CSV")
        self.btn_export_csv.setObjectName("btn_primary")
        self.btn_export_csv.clicked.connect(self.export_history_csv)
        actions_layout.addWidget(self.btn_export_csv)
        
        layout.addLayout(actions_layout)

    # --- TAB 3: MANAGE ENROLMENTS ---
    def setup_enrollment_tab(self):
        layout = QHBoxLayout(self.tab_enrollment)
        
        # Left pane: List of enrolled students
        left_group = QGroupBox("Registered Individual Enrolments")
        left_layout = QVBoxLayout(left_group)
        
        self.table_students = QTableWidget(0, 2)
        self.table_students.setHorizontalHeaderLabels(["Name", "Date Enrolled"])
        self.table_students.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        left_layout.addWidget(self.table_students)
        
        self.btn_delete_student = QPushButton("Delete Selected Record")
        self.btn_delete_student.setObjectName("btn_danger")
        self.btn_delete_student.clicked.connect(self.delete_student)
        left_layout.addWidget(self.btn_delete_student)
        
        layout.addWidget(left_group, 2)
        
        # Right pane: Register new student form
        right_group = QGroupBox("Enroll New Face Profile")
        right_layout = QVBoxLayout(right_group)
        
        form_layout = QFormLayout()
        self.txt_enroll_name = QLineEdit()
        self.txt_enroll_name.setPlaceholderText("Enter full name...")
        form_layout.addRow("Full Name:", self.txt_enroll_name)
        right_layout.addLayout(form_layout)
        
        # Methods to add image
        right_layout.addWidget(QLabel("Choose Image Enrollment Source:"))
        
        self.btn_choose_file = QPushButton("Choose Image File (JPEG/PNG)")
        self.btn_choose_file.clicked.connect(self.enroll_via_file)
        right_layout.addWidget(self.btn_choose_file)
        
        self.btn_snap_camera = QPushButton("Capture From Live Camera Feed")
        self.btn_snap_camera.clicked.connect(self.enroll_via_camera_snap)
        right_layout.addWidget(self.btn_snap_camera)
        
        self.btn_import_pdf = QPushButton("Render & Import From PDF Document")
        self.btn_import_pdf.clicked.connect(self.enroll_via_pdf)
        right_layout.addWidget(self.btn_import_pdf)
        
        right_layout.addStretch()
        layout.addWidget(right_group, 1)

    # --- CONTROLLER / LOGIC METHODS ---

    @Slot(np.ndarray)
    def update_frame(self, frame):
        # Convert BGR frame to RGB for PySide QImage
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # Scale to QLabel preserving ratio
        scaled_pixmap = QPixmap.fromImage(qt_image).scaled(
            self.lbl_video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.lbl_video.setPixmap(scaled_pixmap)

    @Slot(str)
    def on_face_recognized(self, name):
        # Mark in Database
        is_new, time_marked = mark_attendance(name)
        
        # Update stats/logs
        self.lbl_last_recognized.setText(f"{name} at {time_marked}")
        if is_new:
            self.update_stats()
            self.load_today_attendance()
            self.load_attendance_history()

    @Slot(str)
    def show_thread_error(self, message):
        QMessageBox.warning(self, "Camera Warning", message)
        self.combo_source.setCurrentIndex(1)  # Force toggle to Screen Capture option

    def toggle_feed(self):
        if self.video_thread.isRunning():
            self.video_thread.stop()
            self.btn_toggle_feed.setText("Start Video Feed")
            self.btn_toggle_feed.setObjectName("btn_primary")
            self.lbl_video.setText("Camera Feed Stopped")
            self.lbl_video.setStyleSheet("background-color: #0F0F0F; border: 2px solid #2C2C2C; border-radius: 8px;")
        else:
            source_idx = self.combo_source.currentIndex()
            self.video_thread.source = "webcam" if source_idx == 0 else "screen"
            self.video_thread.start()
            self.btn_toggle_feed.setText("Stop Video Feed")
            self.btn_toggle_feed.setObjectName("btn_danger")
            self.lbl_video.setStyleSheet("border: 2px solid #00E676; border-radius: 8px;")
        
        # Refresh stylesheet to apply new primary/danger coloring
        self.btn_toggle_feed.setStyle(self.btn_toggle_feed.style())

    def on_source_changed(self, index):
        was_running = self.video_thread.isRunning()
        if was_running:
            self.video_thread.stop()
            
        self.video_thread.source = "webcam" if index == 0 else "screen"
        
        if was_running:
            self.video_thread.start()

    def update_stats(self):
        students = get_students()
        self.lbl_stat_enrolled.setText(str(len(students)))
        
        history = get_attendance_history(start_date=datetime.now().strftime('%Y-%m-%d'))
        self.lbl_stat_present.setText(str(len(history)))

    def load_today_attendance(self):
        today_str = datetime.now().strftime('%Y-%m-%d')
        history = get_attendance_history(start_date=today_str)
        
        self.table_today.setRowCount(0)
        for entry in history:
            row_pos = self.table_today.rowCount()
            self.table_today.insertRow(row_pos)
            self.table_today.setItem(row_pos, 0, QTableWidgetItem(entry['name']))
            self.table_today.setItem(row_pos, 1, QTableWidgetItem(entry['time']))

    def load_attendance_history(self):
        search = self.txt_search_name.text()
        start = self.date_start.date().toString("yyyy-MM-dd")
        end = self.date_end.date().toString("yyyy-MM-dd")
        
        history = get_attendance_history(search_query=search, start_date=start, end_date=end)
        
        self.table_history.setRowCount(0)
        for entry in history:
            row_pos = self.table_history.rowCount()
            self.table_history.insertRow(row_pos)
            self.table_history.setItem(row_pos, 0, QTableWidgetItem(entry['name']))
            self.table_history.setItem(row_pos, 1, QTableWidgetItem(entry['date']))
            self.table_history.setItem(row_pos, 2, QTableWidgetItem(entry['time']))

    def reset_history_filters(self):
        self.txt_search_name.clear()
        self.date_start.setDate(QDate.currentDate().addDays(-7))
        self.date_end.setDate(QDate.currentDate())
        self.load_attendance_history()

    def export_history_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export Attendance Logs", "", "CSV Files (*.csv)")
        if not path:
            return
            
        try:
            import csv
            search = self.txt_search_name.text()
            start = self.date_start.date().toString("yyyy-MM-dd")
            end = self.date_end.date().toString("yyyy-MM-dd")
            history = get_attendance_history(search_query=search, start_date=start, end_date=end)
            
            with open(path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Name", "Date", "Time", "Timestamp"])
                for entry in history:
                    writer.writerow([entry['name'], entry['date'], entry['time'], entry['timestamp']])
            
            QMessageBox.information(self, "Export Successful", f"Saved successfully to:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Failed to export: {str(e)}")

    def load_students_table(self):
        students = get_students()
        self.table_students.setRowCount(0)
        
        for student in students:
            row_pos = self.table_students.rowCount()
            self.table_students.insertRow(row_pos)
            self.table_students.setItem(row_pos, 0, QTableWidgetItem(student['name']))
            self.table_students.setItem(row_pos, 1, QTableWidgetItem(student['created_at']))

    def enroll_via_file(self):
        name = self.txt_enroll_name.text().strip().upper()
        if not name:
            QMessageBox.warning(self, "Validation Error", "Please enter a profile name first.")
            return
            
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Enrolment Image", "", "Image Files (*.jpg *.jpeg *.png)")
        if not file_path:
            return
            
        # Copy to Training_images directory
        _, ext = os.path.splitext(file_path)
        dest_filename = f"{name}{ext.lower()}"
        dest_path = os.path.join(TRAINING_DIR, dest_filename)
        
        try:
            # Read and verify image contains a face first
            img = cv2.imread(file_path)
            if img is None:
                raise ValueError("Could not read image file.")
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(img_rgb)
            if not encodings:
                raise ValueError("No faces detected in the selected image. Please use a clear portrait picture.")
                
            # Write to training directory
            cv2.imwrite(dest_path, img)
            
            # Save to Database
            success = add_student(name, dest_path)
            if not success:
                QMessageBox.warning(self, "Enrolment Failed", f"Profile name '{name}' is already enrolled.")
                return
                
            # Reload Model
            self.recognizer.reload_known_faces()
            
            # Refresh tables and stats
            self.txt_enroll_name.clear()
            self.load_students_table()
            self.update_stats()
            QMessageBox.information(self, "Enrolment Success", f"Profile for '{name}' successfully registered!")
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Enrolment failed:\n{str(e)}")

    def enroll_via_camera_snap(self):
        name = self.txt_enroll_name.text().strip().upper()
        if not name:
            QMessageBox.warning(self, "Validation Error", "Please enter a profile name first.")
            return
            
        if not self.video_thread.isRunning() or self.video_thread.last_frame is None:
            QMessageBox.warning(self, "Camera Inactive", "The video feed must be running to capture a photo.")
            return
            
        frame = self.video_thread.last_frame.copy()
        
        # Verify face in the snapped frame
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(img_rgb)
        if not encodings:
            QMessageBox.warning(self, "Enrolment Failed", "No faces detected in current frame. Position yourself clearly in front of camera and try again.")
            return
            
        dest_path = os.path.join(TRAINING_DIR, f"{name}.jpg")
        
        try:
            cv2.imwrite(dest_path, frame)
            success = add_student(name, dest_path)
            if not success:
                QMessageBox.warning(self, "Enrolment Failed", f"Profile name '{name}' is already enrolled.")
                return
                
            self.recognizer.reload_known_faces()
            self.txt_enroll_name.clear()
            self.load_students_table()
            self.update_stats()
            QMessageBox.information(self, "Enrolment Success", f"Profile for '{name}' captured and registered successfully!")
        except Exception as e:
            QMessageBox.critical(self, "Capture Error", f"Failed to save captured frame:\n{str(e)}")

    def enroll_via_pdf(self):
        name = self.txt_enroll_name.text().strip().upper()
        if not name:
            QMessageBox.warning(self, "Validation Error", "Please enter a profile name first.")
            return
            
        pdf_path, _ = QFileDialog.getOpenFileName(self, "Select PDF Document", "", "PDF Files (*.pdf)")
        if not pdf_path:
            return
            
        dest_path = os.path.join(TRAINING_DIR, f"{name}.jpg")
        
        try:
            doc = fitz.open(pdf_path)
            if doc.page_count == 0:
                raise ValueError("PDF document has 0 pages.")
                
            page = doc[0]
            pix = page.get_pixmap(dpi=300)
            
            # Save rendered image
            pix.save(dest_path)
            doc.close()
            
            # Verify face in rendered image
            img = cv2.imread(dest_path)
            if img is None:
                raise ValueError("Failed to read rendered PDF image.")
                
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encodings = face_recognition.face_encodings(img_rgb)
            if not encodings:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                raise ValueError("No faces detected on page 1 of the PDF. Please check the document.")
                
            # Add to DB
            success = add_student(name, dest_path)
            if not success:
                if os.path.exists(dest_path):
                    os.remove(dest_path)
                QMessageBox.warning(self, "Enrolment Failed", f"Profile name '{name}' is already enrolled.")
                return
                
            self.recognizer.reload_known_faces()
            self.txt_enroll_name.clear()
            self.load_students_table()
            self.update_stats()
            QMessageBox.information(self, "Enrolment Success", f"Profile for '{name}' imported from PDF successfully!")
        except Exception as e:
            QMessageBox.critical(self, "PDF Import Error", f"Failed to import from PDF:\n{str(e)}")

    def delete_student(self):
        selected_ranges = self.table_students.selectedRanges()
        if not selected_ranges:
            QMessageBox.warning(self, "Selection Required", "Please select a student record in the table first.")
            return
            
        row = selected_ranges[0].topRow()
        name = self.table_students.item(row, 0).text()
        
        confirm = QMessageBox.question(
            self, "Confirm Delete",
            f"Are you sure you want to delete '{name}'? This will remove their training image and login records.",
            QMessageBox.Yes | QMessageBox.No
        )
        if confirm == QMessageBox.No:
            return
            
        try:
            # Get student info
            students = get_students()
            target_student = next((s for s in students if s['name'] == name), None)
            
            # Remove from DB
            remove_student(name)
            
            # Delete training image file
            if target_student and os.path.exists(target_student['image_path']):
                os.remove(target_student['image_path'])
            else:
                # Fallback to delete matching files in folder just in case
                for f in os.listdir(TRAINING_DIR):
                    f_name, _ = os.path.splitext(f)
                    if f_name.upper() == name:
                        os.remove(os.path.join(TRAINING_DIR, f))
                        
            # Reload Model
            self.recognizer.reload_known_faces()
            
            # Refresh tables and stats
            self.load_students_table()
            self.update_stats()
            self.load_today_attendance()
            self.load_attendance_history()
            
            QMessageBox.information(self, "Success", f"Profile '{name}' deleted successfully.")
        except Exception as e:
            QMessageBox.critical(self, "Deletion Error", f"Failed to delete profile:\n{str(e)}")

    def closeEvent(self, event):
        # Stop background thread on window close
        self.video_thread.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
