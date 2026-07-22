import sys
import os
import cv2
import numpy as np
from datetime import datetime
from PIL import ImageGrab

from db_manager import init_db, mark_attendance
from face_recognizer import FaceRecognizer
import gui_app

def captureScreen(bbox=(300, 300, 990, 830)):
    capScr = np.array(ImageGrab.grab(bbox))
    capScr = cv2.cvtColor(capScr, cv2.COLOR_RGB2BGR)
    return capScr

def main_cli():
    print("Starting Face Recognition Attendance System in CLI Mode...")
    init_db()
    
    recognizer = FaceRecognizer()
    print('Encoding Complete. Starting camera/screen capture...')

    cap = cv2.VideoCapture(0)
    
    while True:
        success, img = cap.read()

        # If webcam not available, use screen capture
        if not success:
            img = captureScreen()

        # Resize for faster processing (0.5x scale)
        imgS = cv2.resize(img, (0, 0), None, 0.5, 0.5)
        imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

        face_locations = recognizer.get_face_locations(imgS)
        face_encodings = recognizer.get_face_encodings(imgS, face_locations)

        for face_encoding, face_loc in zip(face_encodings, face_locations):
            name = recognizer.recognize_face(face_encoding)
            
            y1, x2, y2, x1 = face_loc
            y1, x2, y2, x1 = y1 * 2, x2 * 2, y2 * 2, x1 * 2

            if name:
                color = (0, 255, 0)
                label_name = name
                
                # Mark attendance in SQLite Database
                is_new, time_marked = mark_attendance(name)
                if is_new:
                    print(f"[ATTENDANCE] Marked {name} present at {time_marked}")
            else:
                color = (0, 0, 255)
                label_name = "UNKNOWN"

            # Draw rectangle & name
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), color, cv2.FILLED)
            cv2.putText(img, label_name, (x1 + 6, y2 - 6),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Webcam', img)

        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def main_gui():
    gui_app.main()

if __name__ == "__main__":
    if "--cli" in sys.argv:
        main_cli()
    else:
        main_gui()
