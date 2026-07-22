import os
import cv2
import face_recognition
import numpy as np
from db_manager import add_student, get_students

TRAINING_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Training_images')

# Ensure the Training_images directory exists
if not os.path.exists(TRAINING_DIR):
    os.makedirs(TRAINING_DIR)

class FaceRecognizer:
    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.reload_known_faces()

    def reload_known_faces(self):
        """Loads and encodes all images from Training_images folder and registers them in the database."""
        self.known_encodings = []
        self.known_names = []
        
        # Ensure training directory exists
        if not os.path.exists(TRAINING_DIR):
            os.makedirs(TRAINING_DIR)
            
        my_list = os.listdir(TRAINING_DIR)
        
        # Read from folder and sync with database
        for filename in my_list:
            name, ext = os.path.splitext(filename)
            if ext.lower() in ['.jpg', '.jpeg', '.png']:
                name_upper = name.upper()
                file_path = os.path.join(TRAINING_DIR, filename)
                
                # Check if already in database (we do this by checking get_students)
                # To avoid duplicate check logic inside loop, we'll try to add to db (returns False if already exists)
                add_student(name_upper, file_path)
                
                # Load image and encode
                img = cv2.imread(file_path)
                if img is not None:
                    # Convert to RGB
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    encodings = face_recognition.face_encodings(img_rgb)
                    if len(encodings) > 0:
                        self.known_encodings.append(encodings[0])
                        self.known_names.append(name_upper)
                    else:
                        print(f"Warning: No face found in training image {filename}")
                else:
                    print(f"Warning: Could not read image {filename}")
                    
        print(f"Loaded {len(self.known_names)} known faces: {self.known_names}")

    def recognize_face(self, face_encoding, tolerance=0.6):
        """
        Compares a single face encoding against known faces.
        Returns the matched name (str) or None if no match is close enough.
        """
        if not self.known_encodings:
            return None
            
        # Get boolean matches
        matches = face_recognition.compare_faces(self.known_encodings, face_encoding, tolerance=tolerance)
        # Get face distances
        face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)
        
        if len(face_distances) == 0:
            return None
            
        match_index = np.argmin(face_distances)
        
        if matches[match_index]:
            return self.known_names[match_index]
            
        return None

    def get_face_encodings(self, frame_rgb, face_locations):
        """Extracts face encodings for given face locations in a frame."""
        return face_recognition.face_encodings(frame_rgb, face_locations)

    def get_face_locations(self, frame_rgb):
        """Detects face locations in a frame."""
        return face_recognition.face_locations(frame_rgb)
