#!/usr/bin/env python3
"""
AI Robot with Face Recognition and Following
Uses OpenCV face detection + YOLO for obstacle avoidance
Alternative to face_recognition library that doesn't require dlib
"""

import cv2
import numpy as np
import requests
import time
import math
import pickle
import os
from ultralytics import YOLO
from typing import List, Tuple, Optional, Dict

# --- CONFIGURATION ---
ESP32_IP = "10.159.170.86"
# Try these camera URLs in order:
CAMERA_URLS = [
    0,  # Default webcam (built-in camera)
    "http://10.159.170.209/stream",   # IP Webcam format 1
]

# Navigation parameters
SAFE_DISTANCE = 120  # Minimum distance from obstacles (pixels)
FACE_FOLLOW_DISTANCE = 200  # Preferred distance from face when following
FACE_TARGET_SIZE = 150  # Target face size for following (pixels)

class FaceFollowingRobot:
    """AI Robot that can follow faces while avoiding obstacles"""
    
    def __init__(self):
        print("🧠 Loading AI models...")
        
        # Load YOLO for obstacle detection
        self.yolo_model = YOLO('yolov8n.pt')
        
        # Load OpenCV face detector (Haar Cascade)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Face recognition setup
        self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.known_faces = {}  # {person_id: name}
        self.next_person_id = 0
        self.target_persons = set()  # Set of target person names to follow
        self.primary_target = None  # Primary target person (highest priority)
        self.face_data_dir = "face_data"
        os.makedirs(self.face_data_dir, exist_ok=True)
        
        # Face learning mode
        self.learning_mode = False
        self.learning_person_name = ""
        self.learning_samples = []
        self.learning_target_samples = 15
        
        # Load existing face data
        self.load_face_data()
        
        print("✅ AI models loaded")
        
        self.esp32_url = f"http://{ESP32_IP}/cmd"
        self.last_command = ""
        self.last_command_time = 0
        
        # Modes
        self.mode = "obstacle_avoidance"  # "obstacle_avoidance" or "face_following"
        
        # Obstacle classes for YOLO
        self.obstacle_classes = [
            0,   # person (but we'll treat faces specially)
            1,   # bicycle
            2,   # car
            3,   # motorcycle
            5,   # bus
            6,   # train
            7,   # truck
            9,   # boat
            15,  # cat
            16,  # dog
            39,  # bottle
            41,  # cup
            56,  # chair
            57,  # couch
            58,  # potted plant
            59,  # bed
            60,  # dining table
            61,  # toilet
            62,  # tv
            63,  # laptop
            64,  # mouse
            65,  # remote
            66,  # keyboard
            67,  # cell phone
            70,  # toaster
            72,  # tv
            73,  # laptop
            74,  # mouse
            75,  # remote
            76,  # keyboard
            77,  # cell phone
            78,  # microwave
            79,  # oven
            80,  # toaster
            81,  # sink
            82,  # refrigerator
        ]
        
        self.class_names = self.yolo_model.names
    
    def load_face_data(self):
        """Load previously trained face recognition data"""
        try:
            model_file = os.path.join(self.face_data_dir, "face_recognizer.yml")
            data_file = os.path.join(self.face_data_dir, "face_database.pkl")
            
            if os.path.exists(model_file) and os.path.exists(data_file):
                self.face_recognizer.read(model_file)
                
                with open(data_file, 'rb') as f:
                    data = pickle.load(f)
                    self.known_faces = data['known_faces']
                    self.next_person_id = data['next_person_id']
                    # Handle legacy single target format
                    if 'target_person' in data and data['target_person']:
                        self.target_persons = {data['target_person']}
                        self.primary_target = data['target_person']
                    else:
                        self.target_persons = set(data.get('target_persons', []))
                        self.primary_target = data.get('primary_target', None)
                
                print(f"📂 Loaded {len(self.known_faces)} known faces")
                if self.target_persons:
                    targets_list = list(self.target_persons)
                    print(f"🎯 Target persons: {targets_list}")
                    if self.primary_target:
                        print(f"👑 Primary target: {self.primary_target}")
        except Exception as e:
            print(f"⚠️ Could not load face data: {e}")
    
    def save_face_data(self):
        """Save face recognition data"""
        try:
            model_file = os.path.join(self.face_data_dir, "face_recognizer.yml")
            data_file = os.path.join(self.face_data_dir, "face_database.pkl")
            
            # Save the recognizer model
            if hasattr(self, 'face_images') and len(self.face_images) > 0:
                self.face_recognizer.save(model_file)
            
            # Save face database
            with open(data_file, 'wb') as f:
                pickle.dump({
                    'known_faces': self.known_faces,
                    'next_person_id': self.next_person_id,
                    'target_persons': list(self.target_persons),
                    'primary_target': self.primary_target
                }, f)
            
            print(f"💾 Face data saved")
        except Exception as e:
            print(f"❌ Error saving face data: {e}")
    
    def start_learning_face(self, person_name: str):
        """Start learning a new face"""
        self.learning_mode = True
        self.learning_person_name = person_name
        self.learning_samples = []
        print(f"📖 Learning mode started for: {person_name}")
        print(f"Please look at the camera. Will capture {self.learning_target_samples} samples.")
    
    def add_learning_sample(self, face_roi):
        """Add a face sample during learning mode"""
        if self.learning_mode and len(self.learning_samples) < self.learning_target_samples:
            # Resize face to standard size
            face_resized = cv2.resize(face_roi, (200, 200))
            self.learning_samples.append(face_resized)
            
            samples_left = self.learning_target_samples - len(self.learning_samples)
            print(f"📸 Sample {len(self.learning_samples)}/{self.learning_target_samples} captured ({samples_left} left)")
            
            if len(self.learning_samples) >= self.learning_target_samples:
                self.finish_learning()
    
    def finish_learning(self):
        """Finish learning and train the model"""
        if not self.learning_mode or len(self.learning_samples) == 0:
            return
        
        print(f"🧠 Training model for {self.learning_person_name}...")
        
        # Add person to database
        person_id = self.next_person_id
        self.known_faces[person_id] = self.learning_person_name
        self.next_person_id += 1
        
        # Prepare training data
        if hasattr(self, 'face_images') and hasattr(self, 'face_labels'):
            # Add to existing data
            self.face_images.extend(self.learning_samples)
            self.face_labels.extend([person_id] * len(self.learning_samples))
        else:
            # Create new data
            self.face_images = self.learning_samples.copy()
            self.face_labels = [person_id] * len(self.learning_samples)
        
        # Train the model
        self.face_recognizer.train(self.face_images, np.array(self.face_labels))
        
        # Add as target person and set as primary if first target
        self.target_persons.add(self.learning_person_name)
        if not self.primary_target:
            self.primary_target = self.learning_person_name
        
        # Save data
        self.save_face_data()
        
        print(f"✅ {self.learning_person_name} learned successfully!")
        print(f"🎯 {self.learning_person_name} added to target list")
        if self.primary_target == self.learning_person_name:
            print(f"👑 {self.learning_person_name} set as primary target")
        
        # Reset learning mode
        self.learning_mode = False
        self.learning_person_name = ""
        self.learning_samples = []
    
    def recognize_face(self, face_roi):
        """Recognize a face"""
        if not hasattr(self, 'face_images') or len(self.face_images) == 0:
            return None, 0
        
        try:
            face_resized = cv2.resize(face_roi, (200, 200))
            person_id, confidence = self.face_recognizer.predict(face_resized)
            
            # Lower confidence = better match (0 = perfect match)
            if confidence < 80:  # Recognition threshold
                name = self.known_faces.get(person_id, "Unknown")
                return name, confidence
            else:
                return None, confidence
        except Exception as e:
            return None, 100
        
    def send_command(self, command: str) -> bool:
        """Send movement command to ESP32"""
        now = time.time()
        
        if command != self.last_command or (now - self.last_command_time > 0.4):
            try:
                response = requests.get(f"{self.esp32_url}?d={command}", timeout=2.0)
                self.last_command = command
                self.last_command_time = now
                print(f"🎮 {command} -> HTTP {response.status_code}")
                return True
            except requests.exceptions.RequestException as e:
                print(f"❌ Command failed: {e}")
                return False
        return True
    
    def detect_faces(self, frame) -> List[Dict]:
        """Detect faces using OpenCV Haar Cascade and recognize them"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        face_data = []
        for (x, y, w, h) in faces:
            center_x = x + w // 2
            center_y = y + h // 2
            
            # Extract face ROI for recognition
            face_roi = gray[y:y+h, x:x+w]
            
            # Recognize face
            recognized_name, confidence = self.recognize_face(face_roi)
            
            # Check if this is a target person
            is_target = (recognized_name in self.target_persons) if recognized_name else False
            is_primary = (recognized_name == self.primary_target) if recognized_name else False
            
            face_data.append({
                'bbox': (x, y, x + w, y + h),
                'center': (center_x, center_y),
                'size': max(w, h),
                'area': w * h,
                'roi': face_roi,
                'name': recognized_name,
                'confidence': confidence,
                'is_target': is_target,
                'is_primary': is_primary
            })
            
            # Add learning sample if in learning mode
            if self.learning_mode:
                self.add_learning_sample(face_roi)
        
        # Sort by priority: primary target first, then other targets, then by area
        face_data.sort(key=lambda f: (not f['is_primary'], not f['is_target'], -f['area']))
        return face_data
    
    def detect_obstacles(self, frame, exclude_faces=True) -> List[Dict]:
        """Detect obstacles using YOLO, optionally excluding face areas"""
        results = self.yolo_model(frame, verbose=False)
        obstacles = []
        
        # Get face areas to exclude if needed
        face_areas = []
        if exclude_faces:
            faces = self.detect_faces(frame)
            face_areas = [face['bbox'] for face in faces]
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Only consider obstacles with reasonable confidence
                    if conf > 0.3 and cls in self.obstacle_classes:
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        
                        # Check if this obstacle overlaps with a face area
                        if exclude_faces:
                            overlaps_face = False
                            for fx1, fy1, fx2, fy2 in face_areas:
                                if not (x2 < fx1 or x1 > fx2 or y2 < fy1 or y1 > fy2):
                                    overlaps_face = True
                                    break
                            
                            if overlaps_face:
                                continue  # Skip this obstacle as it's probably a person's body
                        
                        obstacles.append({
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'center': (center_x, center_y),
                            'confidence': conf,
                            'name': self.class_names[cls]
                        })
        
        return obstacles
    
    def face_following_navigation(self, frame, faces: List[Dict], obstacles: List[Dict]) -> str:
        """Navigate to follow target persons (prioritizing primary target) while avoiding obstacles"""
        if not faces:
            return 's'  # Stop if no faces
        
        # Find the best target face to follow
        target_face = None
        
        if self.target_persons:
            # Look for primary target first
            if self.primary_target:
                for face in faces:
                    if face['is_primary']:
                        target_face = face
                        break
            
            # If no primary target found, look for any target person
            if target_face is None:
                for face in faces:
                    if face['is_target']:
                        target_face = face
                        break
        
        # If no target persons found, use the largest face
        if target_face is None:
            target_face = faces[0]
        
        face_center_x, face_center_y = target_face['center']
        face_size = target_face['size']
        
        frame_height, frame_width = frame.shape[:2]
        frame_center_x = frame_width // 2
        
        # Check for obstacles in front
        front_clear = True
        for obstacle in obstacles:
            obs_center_x, obs_center_y = obstacle['center']
            # Check if obstacle is in front path
            if abs(obs_center_x - frame_center_x) < 100 and obs_center_y > frame_height // 2:
                front_clear = False
                break
        
        # Decision logic for face following
        x_diff = face_center_x - frame_center_x
        
        # If face is too small, move forward (but check obstacles)
        if face_size < FACE_TARGET_SIZE - 30:
            if front_clear:
                return 'f'  # Move forward toward face
            else:
                # Face is far but obstacle in way - turn toward face
                return 'l' if x_diff < 0 else 'r'
        
        # If face is too large, move backward
        elif face_size > FACE_TARGET_SIZE + 30:
            return 'b'  # Move back from face
        
        # Face is right size, adjust position left/right
        else:
            if abs(x_diff) < 30:
                return 's'  # Face is centered and right distance
            elif x_diff < -50:
                return 'l'  # Turn left to center face
            elif x_diff > 50:
                return 'r'  # Turn right to center face
            else:
                return 's'  # Small adjustment, stay put
    
    def obstacle_avoidance_navigation(self, frame, obstacles: List[Dict]) -> str:
        """Standard obstacle avoidance navigation"""
        if not obstacles:
            return 'f'  # No obstacles, go forward
        
        frame_height, frame_width = frame.shape[:2]
        
        # Check forward path
        forward_zone_bottom = frame_height - 50
        forward_zone_top = forward_zone_bottom - 200
        forward_zone_left = (frame_width - 150) // 2
        forward_zone_right = forward_zone_left + 150
        
        obstacles_ahead = []
        for obstacle in obstacles:
            center_x, center_y = obstacle['center']
            if forward_zone_left <= center_x <= forward_zone_right and forward_zone_top <= center_y <= forward_zone_bottom:
                obstacles_ahead.append(obstacle)
        
        if not obstacles_ahead:
            return 'f'  # Path clear, go forward
        
        # Analyze obstacle distribution
        left_count = sum(1 for obs in obstacles if obs['center'][0] < frame_width // 2)
        right_count = len(obstacles) - left_count
        
        if left_count < right_count:
            return 'l'  # More obstacles on right, turn left
        elif right_count < left_count:
            return 'r'  # More obstacles on left, turn right
        else:
            return 'l'  # Equal obstacles, default turn left
    
    def draw_debug_overlay(self, frame, faces: List[Dict], obstacles: List[Dict], command: str):
        """Draw debug information on frame"""
        # Draw faces
        for i, face in enumerate(faces):
            x1, y1, x2, y2 = face['bbox']
            
            # Color coding based on target status
            if face['is_primary']:
                color = (255, 0, 255)  # Purple for primary target
                thickness = 5
            elif face['is_target']:
                color = (0, 255, 255)  # Cyan for other targets
                thickness = 4
            elif i == 0:
                color = (0, 255, 0)    # Green for primary face (if no targets)
                thickness = 3
            else:
                color = (128, 128, 128)  # Gray for other faces
                thickness = 2
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            # Face info with recognition
            if face['name']:
                if face['is_primary']:
                    label = f"PRIMARY: {face['name']} ({face['confidence']:.0f})"
                elif face['is_target']:
                    label = f"TARGET: {face['name']} ({face['confidence']:.0f})"
                else:
                    label = f"{face['name']} ({face['confidence']:.0f})"
            else:
                label = f"Unknown: {face['size']}px"
            
            # Handle long labels
            if len(label) > 25:
                label = label[:22] + "..."
            
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        
        # Draw obstacles
        for obstacle in obstacles:
            x1, y1, x2, y2 = obstacle['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            label = f"{obstacle['name']}: {obstacle['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        
        # Mode and status display
        mode_color = (255, 0, 255) if self.mode == "face_following" else (0, 255, 0)
        cv2.putText(frame, f"Mode: {self.mode.upper()}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, mode_color, 2)
        
        # Recognition status
        if self.learning_mode:
            learning_color = (0, 255, 255)
            progress = len(self.learning_samples)
            cv2.putText(frame, f"LEARNING: {self.learning_person_name} ({progress}/{self.learning_target_samples})", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, learning_color, 2)
        else:
            target_info = f"Targets: {len(self.target_persons)}"
            if self.primary_target:
                target_info += f" | Primary: {self.primary_target}"
            cv2.putText(frame, f"Known: {len(self.known_faces)} | {target_info}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        cv2.putText(frame, f"Faces: {len(faces)} | Obstacles: {len(obstacles)}", (10, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Command: {command.upper()}", (10, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw target size indicator for face following
        if self.mode == "face_following" and faces:
            frame_height, frame_width = frame.shape[:2]
            center_x, center_y = frame_width // 2, frame_height // 2
            
            # Draw target face size circle
            cv2.circle(frame, (center_x, center_y), FACE_TARGET_SIZE // 2, (255, 0, 255), 2)
            cv2.putText(frame, "TARGET SIZE", (center_x - 50, center_y + FACE_TARGET_SIZE // 2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    
    def run(self):
        """Main control loop"""
        print("🚀 Starting AI Face Following Robot...")
        
        # Test ESP32 connection
        try:
            response = requests.get(f"http://{ESP32_IP}/", timeout=3)
            print("✅ ESP32 connected")
        except:
            print("⚠️  Warning: ESP32 not reachable")
        
        # Connect to camera
        cap = None
        working_url = None
        
        for url in CAMERA_URLS:
            print(f"🔍 Trying camera: {url}")
            test_cap = cv2.VideoCapture(url)
            if test_cap.isOpened():
                ret, frame = test_cap.read()
                if ret and frame is not None:
                    print(f"✅ Camera connected: {url}")
                    cap = test_cap
                    working_url = url
                    break
                else:
                    test_cap.release()
            else:
                test_cap.release()
        
        if cap is None:
            print("❌ Cannot connect to any camera!")
            return
        
        print("\n🎮 CONTROLS:")
        print("- 'q': Quit")
        print("- 's': Emergency stop")
        print("- 'a': Toggle autonomous obstacle avoidance")
        print("- 'f': Toggle face following mode")
        print("- 'l': Learn new face (enter name in terminal)")
        print("- 't': Add/remove target person")
        print("- 'p': Set primary target person")
        print("- 'v': View all known faces and targets")
        print("- 'c': Clear all learned faces")
        print("- Robot follows primary target first, then other targets")
        
        autonomous_mode = False
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                continue
            
            frame_count += 1
            
            # Detect faces and obstacles
            faces = self.detect_faces(frame)
            obstacles = self.detect_obstacles(frame, exclude_faces=(self.mode == "face_following"))
            
            # Navigation logic
            command = 's'  # Default stop
            
            if autonomous_mode:
                if self.mode == "face_following":
                    command = self.face_following_navigation(frame, faces, obstacles)
                else:
                    command = self.obstacle_avoidance_navigation(frame, obstacles)
                
                # Send command
                self.send_command(command)
                
                # Log every 30 frames
                if frame_count % 30 == 0:
                    if self.mode == "face_following":
                        target_info = "No target" 
                        if faces:
                            target_face = next((f for f in faces if f['is_target']), faces[0])
                            if target_face['is_target']:
                                target_info = f"Following {target_face['name']}"
                            else:
                                target_info = f"Largest face ({target_face['size']}px)"
                        print(f"👤 {len(faces)} faces, {target_info}, {len(obstacles)} obstacles, command: {command}")
                    else:
                        obstacle_names = [obs['name'] for obs in obstacles[:3]]  # Show first 3
                        print(f"🧭 Obstacles: {len(obstacles)} ({', '.join(obstacle_names)}), command: {command}")
            
            # Draw debug overlay
            self.draw_debug_overlay(frame, faces, obstacles, command)
            
            # Show frame
            cv2.imshow("AI Face Following Robot", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Shutting down...")
                self.send_command('s')
                break
            elif key == ord('a'):
                autonomous_mode = not autonomous_mode
                if autonomous_mode:
                    self.mode = "obstacle_avoidance"
                status = "ON" if autonomous_mode else "OFF"
                print(f"🤖 Autonomous obstacle avoidance: {status}")
                if not autonomous_mode:
                    self.send_command('s')
            elif key == ord('f'):
                if autonomous_mode:
                    self.mode = "face_following" if self.mode == "obstacle_avoidance" else "obstacle_avoidance"
                    print(f"👤 Mode changed to: {self.mode}")
                else:
                    autonomous_mode = True
                    self.mode = "face_following"
                    print("👤 Face following mode activated!")
            elif key == ord('l'):
                if not self.learning_mode:
                    print("\n📖 LEARN NEW FACE")
                    name = input("Enter person's name: ").strip()
                    if name:
                        self.start_learning_face(name)
                    else:
                        print("❌ No name entered")
                else:
                    print("⚠️ Already in learning mode!")
            elif key == ord('t'):
                if len(self.known_faces) > 0:
                    print(f"\n🎯 MANAGE TARGET PERSONS")
                    print(f"Known people: {list(self.known_faces.values())}")
                    print(f"Current targets: {list(self.target_persons)}")
                    name = input("Enter person's name to add/remove from targets: ").strip()
                    if name in self.known_faces.values():
                        if name in self.target_persons:
                            self.target_persons.remove(name)
                            if self.primary_target == name:
                                # Set new primary target if available
                                self.primary_target = next(iter(self.target_persons), None)
                            print(f"❌ {name} removed from targets")
                        else:
                            self.target_persons.add(name)
                            if not self.primary_target:
                                self.primary_target = name
                            print(f"✅ {name} added to targets")
                        self.save_face_data()
                        print(f"🎯 Current targets: {list(self.target_persons)}")
                    else:
                        print("❌ Person not found in database")
                else:
                    print("❌ No people learned yet. Press 'l' to learn faces first.")
            elif key == ord('p'):
                if self.target_persons:
                    print(f"\n👑 SET PRIMARY TARGET")
                    print(f"Target persons: {list(self.target_persons)}")
                    name = input("Enter primary target name: ").strip()
                    if name in self.target_persons:
                        self.primary_target = name
                        self.save_face_data()
                        print(f"👑 Primary target set to: {name}")
                    else:
                        print("❌ Person not in target list")
                else:
                    print("❌ No target persons set. Press 't' to add targets first.")
            elif key == ord('v'):
                print(f"\n👥 FACE DATABASE STATUS")
                print(f"Known faces: {list(self.known_faces.values())}")
                print(f"Target persons: {list(self.target_persons)}")
                print(f"Primary target: {self.primary_target or 'None'}")
                print(f"Total known: {len(self.known_faces)} | Targets: {len(self.target_persons)}")
            elif key == ord('c'):
                print("\n🗑️ CLEAR ALL FACES")
                confirm = input("Are you sure? This will delete all learned faces (y/N): ").strip().lower()
                if confirm == 'y':
                    self.known_faces = {}
                    self.next_person_id = 0
                    self.target_persons = set()
                    self.primary_target = None
                    self.learning_mode = False
                    self.learning_samples = []
                    # Clear saved files
                    import shutil
                    if os.path.exists(self.face_data_dir):
                        shutil.rmtree(self.face_data_dir)
                        os.makedirs(self.face_data_dir, exist_ok=True)
                    print("🗑️ All faces cleared")
                else:
                    print("❌ Cancelled")
            elif key == ord('s'):
                print("🛑 Emergency stop")
                autonomous_mode = False
                self.send_command('s')
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

def main():
    print("👤 AI Face Following Robot with Recognition")
    print("==========================================")
    print("Features:")
    print("- Face detection and recognition")
    print("- Learn and follow specific people")
    print("- YOLO obstacle avoidance") 
    print("- No dlib required - uses OpenCV!")
    print()
    
    robot = FaceFollowingRobot()
    robot.run()

if __name__ == "__main__":
    main()
