#!/usr/bin/env python3
import cv2
import numpy as np
import requests
import time

# --- CONFIGURATION ---
ESP32_IP = "10.159.170.86"
STREAM_URL = "http://192.0.0.4:8080a/video"

# Color tracking values (HSV) - TUNE THESE with calibrate_colors.py
LOWER_FRONT_COLOR = np.array([35, 100, 100])   # Green marker (front)
UPPER_FRONT_COLOR = np.array([85, 255, 255])
LOWER_BACK_COLOR = np.array([100, 150, 100])   # Blue marker (back)
UPPER_BACK_COLOR = np.array([130, 255, 255])

# Navigation settings
DANGER_ZONE_WIDTH = 100
DANGER_ZONE_LENGTH = 150
OBSTACLE_THRESHOLD = 500

# --- Global Variables ---
esp32_url = f"http://{ESP32_IP}/cmd"
last_command_time = 0
last_command = ""

def send_command(command):
    """Sends a command to the ESP32 with improved error handling"""
    global last_command, last_command_time
    now = time.time()
    
    # Rate limiting: only send new commands or repeat after 0.5s
    if command != last_command or (now - last_command_time > 0.5):
        try:
            response = requests.get(f"{esp32_url}?d={command}", timeout=2.0)
            last_command = command
            last_command_time = now
            print(f"✓ Command sent: {command} (Status: {response.status_code})")
            return True
        except requests.exceptions.Timeout:
            print(f"⚠️  Timeout sending command: {command}")
            return False
        except requests.exceptions.RequestException as e:
            print(f"✗ Network error sending {command}: {e}")
            return False
    return True  # Command was rate-limited but that's okay

def find_color_centroid(frame, hsv_frame, lower_bound, upper_bound):
    """Finds the (x, y) center of a specified color in the frame."""
    mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
    
    # Clean up the mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 50:  # Ignore tiny detections
            M = cv2.moments(largest_contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return (cx, cy)
    return None

def create_obstacle_mask(current_frame, background_frame):
    """Create mask showing obstacles (differences from background)"""
    if background_frame is None:
        return None
        
    # Convert to grayscale for comparison
    gray_current = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
    gray_background = cv2.cvtColor(background_frame, cv2.COLOR_BGR2GRAY)
    
    # Calculate absolute difference
    diff = cv2.absdiff(gray_background, gray_current)
    
    # Apply threshold to get binary mask
    _, obstacle_mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
    
    # Clean up the mask
    kernel = np.ones((5,5), np.uint8)
    obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_OPEN, kernel)
    obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_CLOSE, kernel)
    
    return obstacle_mask

def check_collision(front_pos, back_pos, obstacle_mask):
    """Check if robot's path has obstacles"""
    if not front_pos or not back_pos or obstacle_mask is None:
        return False, None
    
    # Calculate robot's direction
    dir_vector = np.array(front_pos, dtype=np.float32) - np.array(back_pos, dtype=np.float32)
    vector_magnitude = np.linalg.norm(dir_vector)
    
    if vector_magnitude < 10:  # Markers too close
        return False, None
    
    # Normalize direction vector
    norm_dir = dir_vector / vector_magnitude
    
    # Create danger zone polygon
    front_pos_arr = np.array(front_pos, dtype=np.float32)
    perpendicular = np.array([-norm_dir[1], norm_dir[0]], dtype=np.float32)
    
    p1 = front_pos_arr + norm_dir * 20 - perpendicular * (DANGER_ZONE_WIDTH / 2)
    p2 = p1 + norm_dir * DANGER_ZONE_LENGTH
    p3 = p2 + perpendicular * DANGER_ZONE_WIDTH
    p4 = p1 + perpendicular * DANGER_ZONE_WIDTH
    
    danger_zone_pts = np.array([p1, p2, p3, p4], dtype=np.int32)
    
    # Create danger zone mask
    danger_mask = np.zeros(obstacle_mask.shape, dtype="uint8")
    cv2.drawContours(danger_mask, [danger_zone_pts], -1, 255, -1)
    
    # Remove robot markers from obstacle detection
    cv2.circle(obstacle_mask, front_pos, 25, 0, -1)
    cv2.circle(obstacle_mask, back_pos, 25, 0, -1)
    
    # Check for collision
    collision_mask = cv2.bitwise_and(danger_mask, obstacle_mask)
    collision_pixels = cv2.countNonZero(collision_mask)
    
    has_collision = collision_pixels > OBSTACLE_THRESHOLD
    return has_collision, danger_zone_pts

def main():
    print("🤖 Enhanced Robot Control System")
    print("================================")
    print(f"ESP32 IP: {ESP32_IP}")
    print(f"Camera: {STREAM_URL}")
    print()
    print("INSTRUCTIONS:")
    print("1. First run 'calibrate_colors.py' to tune marker detection")
    print("2. Press 'b' to capture background (empty scene)")
    print("3. Press 'a' to start autonomous mode")
    print("4. Press 's' to stop, 'q' to quit")
    print()
    
    # Test ESP32 connection
    try:
        response = requests.get(f"http://{ESP32_IP}/", timeout=3)
        print("✓ ESP32 connection verified")
    except:
        print("⚠️  Warning: Cannot reach ESP32 - check IP address and network")
    
    # Connect to camera
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"✗ ERROR: Cannot connect to camera at {STREAM_URL}")
        return
    
    print("✓ Camera connected")
    print("\nSystem ready! Use controls to operate robot.")
    
    # State variables
    autonomous_mode = False
    background_frame = None
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("✗ Failed to grab frame")
            time.sleep(1)
            continue
            
        frame_count += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Find robot markers
        front_pos = find_color_centroid(frame, hsv, LOWER_FRONT_COLOR, UPPER_FRONT_COLOR)
        back_pos = find_color_centroid(frame, hsv, LOWER_BACK_COLOR, UPPER_BACK_COLOR)
        
        # Create obstacle mask
        obstacle_mask = create_obstacle_mask(frame, background_frame)
        
        # Navigation logic
        if autonomous_mode:
            if front_pos and back_pos and obstacle_mask is not None:
                print(f"🎯 Frame {frame_count}: Robot detected at front={front_pos}, back={back_pos}")
                
                # Check for collision
                has_collision, danger_zone = check_collision(front_pos, back_pos, obstacle_mask)
                
                if has_collision:
                    send_command('l')  # Turn left
                    print("🚨 Obstacle detected - turning left")
                else:
                    send_command('f')  # Go forward
                    print("✅ Path clear - moving forward")
                    
                # Draw danger zone
                if danger_zone is not None:
                    color = (0, 0, 255) if has_collision else (0, 255, 0)
                    cv2.drawContours(frame, [danger_zone], -1, color, 2)
                    
            else:
                # Missing required elements
                missing = []
                if not front_pos: missing.append("front marker")
                if not back_pos: missing.append("back marker")
                if obstacle_mask is None: missing.append("background")
                
                print(f"⏸️  Stopping - missing: {', '.join(missing)}")
                send_command('s')
        
        # Draw markers
        if front_pos:
            cv2.circle(frame, front_pos, 15, (0, 255, 0), 3)
            cv2.putText(frame, "FRONT", (front_pos[0]+20, front_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if back_pos:
            cv2.circle(frame, back_pos, 15, (255, 0, 0), 3)
            cv2.putText(frame, "BACK", (back_pos[0]+20, back_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        if front_pos and back_pos:
            cv2.line(frame, back_pos, front_pos, (255, 255, 0), 3)
        
        # Display status
        mode_text = "AUTONOMOUS ON" if autonomous_mode else "AUTONOMOUS OFF"
        mode_color = (0, 255, 0) if autonomous_mode else (0, 0, 255)
        cv2.putText(frame, mode_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, mode_color, 2)
        
        detection_status = f"Front: {'✓' if front_pos else '✗'}  Back: {'✓' if back_pos else '✗'}"
        cv2.putText(frame, detection_status, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if background_frame is None:
            cv2.putText(frame, "Press 'b' to capture background", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Show frames
        cv2.imshow("Robot View", frame)
        if obstacle_mask is not None:
            cv2.imshow("Obstacles", obstacle_mask)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("👋 Shutting down...")
            send_command('s')
            break
        elif key == ord('a'):
            autonomous_mode = not autonomous_mode
            status = "ON" if autonomous_mode else "OFF"
            print(f"🤖 Autonomous mode: {status}")
            if not autonomous_mode:
                send_command('s')
        elif key == ord('s'):
            print("🛑 Manual stop")
            autonomous_mode = False
            send_command('s')
        elif key == ord('b'):
            background_frame = frame.copy()
            print("📸 Background captured!")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
