#!/usr/bin/env python3
"""
AI-Powered Robot Navigation System
Uses YOLOv8 for object detection and ArUco markers for robot tracking
Implements intelligent obstacle avoidance with deep learning
"""

import cv2
import numpy as np
import requests
import time
import math
from ultralytics import YOLO
from typing import List, Tuple, Optional, Dict
import json

# --- CONFIGURATION ---
ESP32_IP = "10.159.170.86"
STREAM_URL = "http://192.0.0.4:8080a/video"

# Navigation parameters
SAFE_DISTANCE = 150  # Minimum distance from obstacles (pixels)
ROBOT_WIDTH = 100    # Robot width for path planning (pixels)
TURN_ANGLE = 30      # Degrees to turn when avoiding obstacles
MAX_DETECTION_AGE = 1.0  # Seconds before detection expires

# ArUco marker configuration for robot tracking
ARUCO_DICT = cv2.aruco.DICT_6X6_250
ARUCO_PARAMS = cv2.aruco.DetectorParameters_create()
ROBOT_MARKER_ID = 0  # Front marker ID
ROBOT_BACK_ID = 1    # Back marker ID (optional)

class ObjectDetector:
    """YOLO-based object detection system"""
    
    def __init__(self):
        print("🧠 Loading YOLOv8 model...")
        self.model = YOLO('yolov8n.pt')  # Using nano model for speed
        print("✅ YOLO model loaded successfully")
        
        # Classes to consider as obstacles (COCO dataset)
        self.obstacle_classes = [
            0,   # person
            1,   # bicycle
            2,   # car
            3,   # motorcycle
            5,   # bus
            6,   # train
            7,   # truck
            9,   # boat
            15,  # cat
            16,  # dog
            56,  # chair
            57,  # couch
            58,  # potted plant
            60,  # dining table
            62,  # tv
            64,  # mouse
            65,  # remote
            66,  # keyboard
            67,  # cell phone
            72,  # tv
            73,  # laptop
            74,  # mouse
            75,  # remote
            76,  # keyboard
            77,  # cell phone
        ]
        
        # Get class names
        self.class_names = self.model.names
        
    def detect_objects(self, frame) -> List[Dict]:
        """Detect objects in frame and return obstacle information"""
        results = self.model(frame, verbose=False)
        obstacles = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get box coordinates and confidence
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Only consider high-confidence detections of obstacle classes
                    if conf > 0.3 and cls in self.obstacle_classes:
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)
                        width = int(x2 - x1)
                        height = int(y2 - y1)
                        
                        obstacles.append({
                            'bbox': (int(x1), int(y1), int(x2), int(y2)),
                            'center': (center_x, center_y),
                            'size': (width, height),
                            'confidence': conf,
                            'class': cls,
                            'name': self.class_names[cls],
                            'timestamp': time.time()
                        })
        
        return obstacles

class RobotTracker:
    """ArUco marker-based robot tracking system"""
    
    def __init__(self):
        self.aruco_dict = cv2.aruco.Dictionary_get(ARUCO_DICT)
        self.aruco_params = ARUCO_PARAMS
        self.robot_position = None
        self.robot_heading = None
        self.last_detection_time = 0
        
    def detect_robot(self, frame) -> Optional[Dict]:
        """Detect robot using ArUco markers"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        
        robot_data = {
            'front_marker': None,
            'back_marker': None,
            'position': None,
            'heading': None,
            'detected': False
        }
        
        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                corner = corners[i][0]
                center_x = int(np.mean(corner[:, 0]))
                center_y = int(np.mean(corner[:, 1]))
                
                if marker_id == ROBOT_MARKER_ID:
                    robot_data['front_marker'] = (center_x, center_y)
                elif marker_id == ROBOT_BACK_ID:
                    robot_data['back_marker'] = (center_x, center_y)
        
        # Calculate robot position and heading if we have markers
        if robot_data['front_marker']:
            robot_data['detected'] = True
            robot_data['position'] = robot_data['front_marker']
            self.last_detection_time = time.time()
            
            # Calculate heading if we have both markers
            if robot_data['back_marker']:
                front = np.array(robot_data['front_marker'])
                back = np.array(robot_data['back_marker'])
                direction_vector = front - back
                robot_data['heading'] = math.atan2(direction_vector[1], direction_vector[0])
        
        return robot_data

class PathPlanner:
    """Intelligent path planning with obstacle avoidance"""
    
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.center_x = frame_width // 2
        self.center_y = frame_height // 2
        
    def calculate_obstacle_forces(self, robot_pos: Tuple[int, int], obstacles: List[Dict]) -> Tuple[float, float]:
        """Calculate repulsive forces from obstacles using artificial potential fields"""
        total_force_x = 0
        total_force_y = 0
        
        robot_x, robot_y = robot_pos
        
        for obstacle in obstacles:
            obs_x, obs_y = obstacle['center']
            
            # Calculate distance to obstacle
            dx = robot_x - obs_x
            dy = robot_y - obs_y
            distance = math.sqrt(dx*dx + dy*dy)
            
            if distance < SAFE_DISTANCE and distance > 0:
                # Calculate repulsive force (inverse square law)
                force_magnitude = (SAFE_DISTANCE - distance) / (distance * distance) * 1000
                
                # Normalize direction
                force_x = (dx / distance) * force_magnitude
                force_y = (dy / distance) * force_magnitude
                
                total_force_x += force_x
                total_force_y += force_y
        
        return total_force_x, total_force_y
    
    def calculate_goal_force(self, robot_pos: Tuple[int, int]) -> Tuple[float, float]:
        """Calculate attractive force toward goal (center-forward)"""
        robot_x, robot_y = robot_pos
        
        # Goal is to move forward (toward top of frame)
        goal_x = robot_x  # Keep same x position
        goal_y = robot_y - 100  # Move forward
        
        dx = goal_x - robot_x
        dy = goal_y - robot_y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance > 0:
            # Attractive force
            force_magnitude = min(distance * 0.5, 100)  # Cap the force
            force_x = (dx / distance) * force_magnitude
            force_y = (dy / distance) * force_magnitude
            return force_x, force_y
        
        return 0, -50  # Default forward force
    
    def plan_movement(self, robot_data: Dict, obstacles: List[Dict]) -> str:
        """Plan robot movement based on current state"""
        if not robot_data['detected'] or not robot_data['position']:
            return 's'  # Stop if robot not detected
        
        robot_pos = robot_data['position']
        
        # Calculate forces
        obstacle_force_x, obstacle_force_y = self.calculate_obstacle_forces(robot_pos, obstacles)
        goal_force_x, goal_force_y = self.calculate_goal_force(robot_pos)
        
        # Combine forces
        total_force_x = obstacle_force_x + goal_force_x
        total_force_y = obstacle_force_y + goal_force_y
        
        # Determine movement command
        force_magnitude = math.sqrt(total_force_x*total_force_x + total_force_y*total_force_y)
        
        if force_magnitude < 10:
            return 'f'  # Move forward if forces are balanced
        
        # Determine primary direction
        if abs(total_force_x) > abs(total_force_y):
            # Horizontal movement is dominant
            if total_force_x > 0:
                return 'r'  # Turn right
            else:
                return 'l'  # Turn left
        else:
            # Vertical movement is dominant
            if total_force_y < 0:
                return 'f'  # Move forward
            else:
                return 'b'  # Move backward (rare)
        
        return 'f'  # Default forward

class RobotController:
    """Main robot control system"""
    
    def __init__(self):
        self.esp32_url = f"http://{ESP32_IP}/cmd"
        self.last_command = ""
        self.last_command_time = 0
        
        # Initialize AI components
        self.detector = ObjectDetector()
        self.tracker = RobotTracker()
        self.path_planner = None  # Will be initialized with frame dimensions
        
        print("🤖 AI Robot Controller initialized")
    
    def send_command(self, command: str) -> bool:
        """Send movement command to ESP32"""
        now = time.time()
        
        # Rate limiting
        if command != self.last_command or (now - self.last_command_time > 0.3):
            try:
                response = requests.get(f"{self.esp32_url}?d={command}", timeout=2.0)
                self.last_command = command
                self.last_command_time = now
                print(f"🎮 Command: {command} -> {response.status_code}")
                return True
            except requests.exceptions.RequestException as e:
                print(f"❌ Command failed: {e}")
                return False
        return True
    
    def draw_debug_info(self, frame, obstacles: List[Dict], robot_data: Dict, planned_command: str):
        """Draw debugging information on frame"""
        # Draw obstacles
        for obstacle in obstacles:
            x1, y1, x2, y2 = obstacle['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            
            # Draw safety zone around obstacle
            center_x, center_y = obstacle['center']
            cv2.circle(frame, (center_x, center_y), SAFE_DISTANCE, (0, 0, 255), 1)
            
            # Label
            label = f"{obstacle['name']}: {obstacle['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Draw robot
        if robot_data['detected'] and robot_data['position']:
            pos = robot_data['position']
            cv2.circle(frame, pos, 20, (0, 255, 0), 3)
            cv2.putText(frame, "ROBOT", (pos[0]+25, pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw heading if available
            if robot_data['heading'] is not None:
                end_x = int(pos[0] + 50 * math.cos(robot_data['heading']))
                end_y = int(pos[1] + 50 * math.sin(robot_data['heading']))
                cv2.arrowedLine(frame, pos, (end_x, end_y), (0, 255, 0), 3)
        
        # Status information
        status_y = 30
        cv2.putText(frame, f"AI Navigation Active", (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Obstacles: {len(obstacles)}", (10, status_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Robot: {'✓' if robot_data['detected'] else '✗'}", (10, status_y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, f"Command: {planned_command}", (10, status_y + 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
    
    def run(self):
        """Main control loop"""
        print("🚀 Starting AI robot navigation...")
        
        # Test ESP32 connection
        try:
            response = requests.get(f"http://{ESP32_IP}/", timeout=3)
            print("✅ ESP32 connected")
        except:
            print("⚠️  Warning: ESP32 not reachable")
        
        # Connect to camera
        cap = cv2.VideoCapture(STREAM_URL)
        if not cap.isOpened():
            print(f"❌ Cannot connect to camera: {STREAM_URL}")
            return
        
        print("✅ Camera connected")
        print("\n🎮 CONTROLS:")
        print("- 'q': Quit")
        print("- 's': Emergency stop")
        print("- 'a': Toggle autonomous mode")
        print("- Place ArUco marker ID 0 on robot front")
        print("- Place ArUco marker ID 1 on robot back (optional)")
        
        autonomous_mode = False
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to grab frame")
                continue
            
            frame_count += 1
            
            # Initialize path planner with frame dimensions
            if self.path_planner is None:
                self.path_planner = PathPlanner(frame.shape[1], frame.shape[0])
                print(f"📏 Frame size: {frame.shape[1]}x{frame.shape[0]}")
            
            # AI Processing
            obstacles = self.detector.detect_objects(frame)
            robot_data = self.tracker.detect_robot(frame)
            
            # Navigation logic
            planned_command = 's'  # Default stop
            
            if autonomous_mode:
                if robot_data['detected']:
                    planned_command = self.path_planner.plan_movement(robot_data, obstacles)
                    if frame_count % 10 == 0:  # Log every 10 frames
                        print(f"🧭 Planning: {len(obstacles)} obstacles, command: {planned_command}")
                else:
                    print("🔍 Robot not detected - stopping")
                
                # Send command
                self.send_command(planned_command)
            
            # Draw debug information
            self.draw_debug_info(frame, obstacles, robot_data, planned_command)
            
            # Show frame
            cv2.imshow("AI Robot Navigation", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("👋 Shutting down...")
                self.send_command('s')
                break
            elif key == ord('a'):
                autonomous_mode = not autonomous_mode
                status = "ON" if autonomous_mode else "OFF"
                print(f"🤖 Autonomous mode: {status}")
                if not autonomous_mode:
                    self.send_command('s')
            elif key == ord('s'):
                print("🛑 Emergency stop")
                autonomous_mode = False
                self.send_command('s')
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()

def main():
    print("🚀 AI-Powered Robot Navigation System")
    print("=====================================")
    controller = RobotController()
    controller.run()

if __name__ == "__main__":
    main()
