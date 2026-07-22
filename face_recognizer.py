import os
import cv2
import face_recognition
import numpy as np
from db_manager import add_student, get_students

try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

TRAINING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Training_images')

if not os.path.exists(TRAINING_DIR):
    os.makedirs(TRAINING_DIR)

class FaceRecognizer:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.reload_known_faces()

    def reload_known_faces(self):
        """Loads and encodes all images from Training_images folder (including auto-converting PDF images)."""
        self.known_encodings = []
        self.known_names = []
        
        if not os.path.exists(TRAINING_DIR):
            os.makedirs(TRAINING_DIR)
            
        my_list = os.listdir(TRAINING_DIR)
        
        # 1. Convert any PDF files in Training_images to JPG
        if HAS_FITZ:
            for filename in my_list:
                if filename.lower().endswith('.pdf'):
                    pdf_path = os.path.join(TRAINING_DIR, filename)
                    base_name = filename[:-4]  # Strip .pdf
                    if not base_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        base_name += ".jpg"
                    jpg_path = os.path.join(TRAINING_DIR, base_name)
                    
                    try:
                        doc = fitz.open(pdf_path)
                        if doc.page_count > 0:
                            page = doc[0]
                            pix = page.get_pixmap(dpi=300)
                            pix.save(jpg_path)
                            print(f"[PDF CONVERT] Auto-converted PDF image {filename} -> {base_name}")
                        doc.close()
                    except Exception as e:
                        print(f"[PDF ERROR] Failed to auto-convert PDF {filename}: {e}")
            
            # Re-fetch directory listing after PDF conversions
            my_list = os.listdir(TRAINING_DIR)

        # 2. Encode all JPG/PNG images
        for filename in my_list:
            name, ext = os.path.splitext(filename)
            if ext.lower() in ['.jpg', '.jpeg', '.png']:
                # Clean up name if it was Manu M.jpg from Manu M.jpg.pdf
                clean_name = os.path.splitext(name)[0] if name.lower().endswith('.jpg') else name
                name_upper = clean_name.upper()
                file_path = os.path.join(TRAINING_DIR, filename)
                
                # Register in SQLite DB
                add_student(name_upper, file_path)
                
                # Load image and compute face encodings
                img = cv2.imread(file_path)
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Try default detection, upsample if needed
                    locs = face_recognition.face_locations(img_rgb)
                    if not locs:
                        locs = face_recognition.face_locations(img_rgb, number_of_times_to_upsample=2)
                        
                    encodings = face_recognition.face_encodings(img_rgb, locs)
                    if len(encodings) > 0:
                        self.known_encodings.append(encodings[0])
                        self.known_names.append(name_upper)
                        print(f"[SUCCESS] Loaded face encoding for: {name_upper}")
                    else:
                        print(f"[WARNING] No face detected in training image {filename}")
                else:
                    print(f"[WARNING] Could not read image {filename}")
                    
        print(f"Total loaded known faces: {len(self.known_names)} -> {self.known_names}")

    def recognize_face(self, face_encoding, tolerance=0.6):
        """
        Compares a single face encoding against known faces.
        Returns the matched name (str) or None.
        """
        if not self.known_encodings:
            return None
            
        matches = face_recognition.compare_faces(self.known_encodings, face_encoding, tolerance=tolerance)
        face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
        
        if len(face_distances) == 0:
            return None
            
        match_index = np.argmin(face_distances)
        
        if matches[match_index]:
            return self.known_names[match_index]
            
        return None

    def get_face_locations(self, frame_rgb):
        """Detects face locations with fallback upsampling for high accuracy."""
        locs = face_recognition.face_locations(frame_rgb)
        if not locs:
            # Fallback to upsample if face is smaller/farther
            locs = face_recognition.face_locations(frame_rgb, number_of_times_to_upsample=2)
        return locs

    def get_face_encodings(self, frame_rgb, face_locations):
        """Extracts face encodings."""
        return face_recognition.face_encodings(frame_rgb, face_locations)
