#!/usr/bin/env python3
"""
Simple Face Recognition System
Uses OpenCV features for face recognition without dlib dependency
Can learn faces and follow specific people
"""

import cv2
import numpy as np
import pickle
import os
from typing import List, Dict, Optional

class SimpleFaceRecognizer:
    """Simple face recognizer using OpenCV LBPH (Local Binary Pattern Histograms)"""
    
    def __init__(self, model_path="face_models"):
        self.model_path = model_path
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Face database
        self.known_faces = {}  # {person_id: name}
        self.next_person_id = 0
        
        # Create model directory
        os.makedirs(model_path, exist_ok=True)
        
        # Load existing model if available
        self.load_model()
        
    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        return faces, gray
        
    def add_person(self, name: str, face_images: List[np.ndarray]) -> int:
        """Add a new person to the database"""
        person_id = self.next_person_id
        self.known_faces[person_id] = name
        self.next_person_id += 1
        
        # Prepare training data
        if hasattr(self, 'face_images') and hasattr(self, 'face_labels'):
            # Add to existing data
            self.face_images.extend(face_images)
            self.face_labels.extend([person_id] * len(face_images))
        else:
            # Create new data
            self.face_images = face_images.copy()
            self.face_labels = [person_id] * len(face_images)
        
        # Retrain the model
        self.train_model()
        return person_id
        
    def train_model(self):
        """Train the face recognition model"""
        if hasattr(self, 'face_images') and len(self.face_images) > 0:
            print(f"🧠 Training model with {len(self.face_images)} face images...")
            self.recognizer.train(self.face_images, np.array(self.face_labels))
            self.save_model()
            print("✅ Model trained successfully")
        
    def recognize_face(self, face_image) -> tuple:
        """Recognize a face image"""
        if not hasattr(self, 'face_images'):
            return None, 0
            
        person_id, confidence = self.recognizer.predict(face_image)
        
        # Lower confidence = better match (0 = perfect match)
        if confidence < 100:  # Threshold for recognition
            name = self.known_faces.get(person_id, "Unknown")
            return name, confidence
        else:
            return None, confidence
            
    def save_model(self):
        """Save the trained model and face database"""
        try:
            # Save the recognizer model
            model_file = os.path.join(self.model_path, "face_recognizer.yml")
            self.recognizer.save(model_file)
            
            # Save face database
            db_file = os.path.join(self.model_path, "face_database.pkl")
            with open(db_file, 'wb') as f:
                pickle.dump({
                    'known_faces': self.known_faces,
                    'next_person_id': self.next_person_id
                }, f)
            
            print(f"💾 Model saved to {self.model_path}")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            
    def load_model(self):
        """Load previously trained model"""
        try:
            model_file = os.path.join(self.model_path, "face_recognizer.yml")
            db_file = os.path.join(self.model_path, "face_database.pkl")
            
            if os.path.exists(model_file) and os.path.exists(db_file):
                # Load recognizer
                self.recognizer.read(model_file)
                
                # Load face database
                with open(db_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_faces = data['known_faces']
                    self.next_person_id = data['next_person_id']
                
                print(f"📂 Loaded model with {len(self.known_faces)} known faces")
                return True
        except Exception as e:
            print(f"⚠️  Could not load existing model: {e}")
        
        return False

def capture_person_faces(name: str, num_samples: int = 20) -> List[np.ndarray]:
    """Capture multiple face samples for a person"""
    print(f"📸 Capturing faces for {name}")
    print(f"Please look at the camera and move your head slightly")
    print(f"Will capture {num_samples} samples. Press SPACE to capture, ESC to cancel")
    
    cap = cv2.VideoCapture(0)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    captured_faces = []
    sample_count = 0
    
    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            continue
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Draw rectangle around face
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # Show capture info
            cv2.putText(frame, f"Capturing: {name}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Samples: {sample_count}/{num_samples}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, "SPACE: Capture | ESC: Cancel", (10, frame.shape[0] - 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
        
        cv2.imshow('Face Capture', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' ') and len(faces) > 0:  # Space to capture
            # Capture the first (largest) face
            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))  # Standardize size
            captured_faces.append(face_roi)
            sample_count += 1
            print(f"📸 Captured sample {sample_count}/{num_samples}")
        elif key == 27:  # ESC to cancel
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    print(f"✅ Captured {len(captured_faces)} face samples for {name}")
    return captured_faces

def test_face_recognition():
    """Test the face recognition system"""
    recognizer = SimpleFaceRecognizer()
    
    cap = cv2.VideoCapture(0)
    
    print("🔍 Face Recognition Test")
    print("Known faces:", list(recognizer.known_faces.values()))
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        faces, gray = recognizer.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            face_roi = cv2.resize(face_roi, (200, 200))
            
            # Recognize face
            name, confidence = recognizer.recognize_face(face_roi)
            
            # Draw results
            if name:
                color = (0, 255, 0)  # Green for recognized
                label = f"{name} ({confidence:.1f})"
            else:
                color = (0, 0, 255)  # Red for unknown
                label = f"Unknown ({confidence:.1f})"
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Show status
        cv2.putText(frame, f"Known faces: {len(recognizer.known_faces)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Face Recognition Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    """Main interface for face recognition system"""
    print("👤 Simple Face Recognition System")
    print("=================================")
    
    recognizer = SimpleFaceRecognizer()
    
    while True:
        print(f"\nKnown faces: {list(recognizer.known_faces.values())}")
        print("\nOptions:")
        print("1. Add new person")
        print("2. Test face recognition")
        print("3. Clear all faces")
        print("4. Exit")
        
        choice = input("Choose option (1-4): ").strip()
        
        if choice == '1':
            name = input("Enter person's name: ").strip()
            if name:
                faces = capture_person_faces(name)
                if faces:
                    recognizer.add_person(name, faces)
                    
        elif choice == '2':
            if recognizer.known_faces:
                test_face_recognition()
            else:
                print("❌ No faces in database. Add some faces first!")
                
        elif choice == '3':
            confirm = input("Are you sure you want to clear all faces? (y/N): ").strip().lower()
            if confirm == 'y':
                recognizer.known_faces = {}
                recognizer.next_person_id = 0
                print("🗑️  All faces cleared")
                
        elif choice == '4':
            print("👋 Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
