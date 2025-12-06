import cv2
import numpy as np
import requests
import time

# --- CONFIGURATION ---
# 1. IP address of your ESP32 (from its Serial Monitor)
ESP32_IP = "10.159.170.86"  # !!! REPLACE THIS !!!

# 2. URL of your phone's video stream
#    (from the IP Webcam app)
#    (This example is for the app "IP Webcam" on Android)
STREAM_URL = "http://192.0.0.4:8080a/video" # !!! REPLACE THIS !!!

# 3. Color tracking values (HSV)
#    These are for a bright, fluorescent green.
#    You MUST tune these for your specific marker color.
LOWER_FRONT_COLOR = np.array([35, 100, 100])
UPPER_FRONT_COLOR = np.array([85, 255, 255])

#    These are for a bright, deep blue.
LOWER_BACK_COLOR = np.array([100, 150, 100])
UPPER_BACK_COLOR = np.array([130, 255, 255])

# Navigation settings
DANGER_ZONE_WIDTH = 100  # Width of the detection box
DANGER_ZONE_LENGTH = 150 # How far ahead to look
OBSTACLE_THRESHOLD = 500  # How many "obstacle pixels" trigger an avoidance

# --- Global Variables ---
esp32_url = f"http://{ESP32_IP}/cmd"
last_command_time = 0
last_command = ""
autonomous_mode = False
background_frame = None

def send_command(command):
    """
    Sends a command to the ESP32.
    Prevents spamming the same command repeatedly.
    """
    global last_command, last_command_time
    now = time.time()
    
    # Only send a new command if it's different,
    # OR if it's the same command but 0.5s have passed (e.g., keep going forward)
    if command != last_command or (now - last_command_time > 0.5):
        try:
            requests.get(f"{esp32_url}?d={command}", timeout=2.0)  # Increased timeout
            last_command = command
            last_command_time = now
            print(f"✓ Sent command: {command}")
        except requests.exceptions.RequestException as e:
            print(f"✗ Error sending command {command}: {e}")

def find_color_centroid(frame, hsv_frame, lower_bound, upper_bound):
    """Finds the (x, y) center of a specified color in the frame."""
    mask = cv2.inRange(hsv_frame, lower_bound, upper_bound)
    
    # Apply morphological operations to clean up the mask
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 50: # Ignore tiny detections
            # Get the center (centroid)
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return (cx, cy)
    return None

def main():
    global autonomous_mode, background_frame

    print("Connecting to video stream...")
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"ERROR: Could not open video stream at {STREAM_URL}")
        print("Please check the URL and ensure the IP Webcam app is running.")
        return

    print("Stream connected!")
    print("\n--- CONTROLS ---")
    print(" 'b' - Capture background (do this with an empty scene!)")
    print(" 'a' - Toggle Autonomous Mode ON/OFF")
    print(" 's' - Force STOP motors (and turn off autonomous mode)")
    print(" 'q' - Quit")
    print("----------------\n")

    frame_fail_count = 0
    max_retries = 5
    
    while True:
        ret, frame = cap.read()
        if not ret:
            frame_fail_count += 1
            print(f"Frame grab failed. Attempt {frame_fail_count}/{max_retries}")
            
            if frame_fail_count >= max_retries:
                print("Too many failed attempts. Exiting...")
                send_command('s')  # Stop the robot
                break
                
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(STREAM_URL)
            continue
        
        # Reset fail count on successful frame
        frame_fail_count = 0
            
        # --- Image Processing ---
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # 1. Find the Robot
        front_pos = find_color_centroid(frame, hsv, LOWER_FRONT_COLOR, UPPER_FRONT_COLOR)
        back_pos = find_color_centroid(frame, hsv, LOWER_BACK_COLOR, UPPER_BACK_COLOR)

        # 2. Find Obstacles
        obstacle_mask = None
        if background_frame is not None:
            # Convert to grayscale for better comparison
            gray_current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_background = cv2.cvtColor(background_frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate absolute difference
            diff = cv2.absdiff(gray_background, gray_current)
            
            # Apply threshold to get binary mask
            _, obstacle_mask = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            
            # Clean up the mask
            kernel = np.ones((5,5), np.uint8)
            obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_OPEN, kernel)
            obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_CLOSE, kernel)
            
            # Remove robot markers from obstacle detection
            if front_pos:
                cv2.circle(obstacle_mask, front_pos, 25, 0, -1)
            if back_pos:
                cv2.circle(obstacle_mask, back_pos, 25, 0, -1)
            
            # Show the obstacle mask
            cv2.imshow("Obstacles", obstacle_mask)

        # --- Navigation Logic ---
        if autonomous_mode and front_pos and back_pos and obstacle_mask is not None:
            # Robot is found, let's navigate
            print(f"🤖 Robot detected! Front: {front_pos}, Back: {back_pos}")
            
            # Draw robot markers
            cv2.circle(frame, front_pos, 10, (0, 255, 0), 2)
            cv2.circle(frame, back_pos, 10, (255, 0, 0), 2)
            cv2.line(frame, back_pos, front_pos, (255, 255, 0), 2)
            
            # Calculate robot's direction vector
            dir_vector = np.array(front_pos, dtype=np.float32) - np.array(back_pos, dtype=np.float32)
            
            # Check if the markers are too close together
            vector_magnitude = np.linalg.norm(dir_vector)
            if vector_magnitude < 10:  # Too close, can't determine direction reliably
                send_command('s')
                cv2.putText(frame, "MARKERS TOO CLOSE", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("Robot View", frame)
                continue
            
            # Normalize the direction vector
            norm_dir = dir_vector / vector_magnitude
            
            # Get the "danger zone" points
            # This is a rectangle projected in front of the robot
            front_pos_arr = np.array(front_pos, dtype=np.float32)
            perpendicular = np.array([-norm_dir[1], norm_dir[0]], dtype=np.float32)
            
            p1 = front_pos_arr + norm_dir * 20 - perpendicular * (DANGER_ZONE_WIDTH / 2)
            p2 = p1 + norm_dir * DANGER_ZONE_LENGTH
            p3 = p2 + perpendicular * DANGER_ZONE_WIDTH
            p4 = p1 + perpendicular * DANGER_ZONE_WIDTH
            
            danger_zone_pts = np.array([p1, p2, p3, p4], dtype=np.int32)
            
            # Create a mask for the danger zone
            danger_mask = np.zeros(frame.shape[:2], dtype="uint8")
            cv2.drawContours(danger_mask, [danger_zone_pts], -1, 255, -1)
            
            # Check for collision:
            # See if the obstacle mask and danger zone mask overlap
            collision = cv2.bitwise_and(danger_mask, obstacle_mask)
            collision_pixels = cv2.countNonZero(collision)
            
            # Display collision info
            cv2.putText(frame, f"Collision pixels: {collision_pixels}", (20, 160), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            if collision_pixels > OBSTACLE_THRESHOLD:
                # OBSTACLE! Turn left.
                send_command('l')
                cv2.drawContours(frame, [danger_zone_pts], -1, (0, 0, 255), 2) # Draw zone in RED
                cv2.putText(frame, "OBSTACLE DETECTED - TURNING", (20, 200), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                # CLEAR! Go forward.
                send_command('f')
                cv2.drawContours(frame, [danger_zone_pts], -1, (0, 255, 0), 2) # Draw zone in GREEN
                cv2.putText(frame, "CLEAR - MOVING FORWARD", (20, 200), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
        elif autonomous_mode:
            # Auto mode is on, but robot isn't visible
            missing_items = []
            if not front_pos:
                missing_items.append("front marker")
            if not back_pos:
                missing_items.append("back marker")
            if obstacle_mask is None:
                missing_items.append("background")
            print(f"🔍 Autonomous mode ON but missing: {', '.join(missing_items)}")
            send_command('s')

        # --- Display ---
        if autonomous_mode:
            cv2.putText(frame, "AUTONOMOUS ON", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "AUTONOMOUS OFF", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
        if background_frame is None:
            cv2.putText(frame, "PRESS 'b' TO CAPTURE BACKGROUND", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        
        # Show detection status
        front_status = "✓" if front_pos else "✗"
        back_status = "✓" if back_pos else "✗"
        cv2.putText(frame, f"Front: {front_status} Back: {back_status}", (frame.shape[1]-200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        cv2.imshow("Robot View", frame)
        
        # --- Key Controls ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            send_command('s')
            break
            
        elif key == ord('a'):
            autonomous_mode = not autonomous_mode
            if autonomous_mode:
                print("Autonomous mode ON")
                if background_frame is None:
                    print("WARNING: Background not set! Press 'b' with an empty scene.")
            else:
                print("Autonomous mode OFF")
                send_command('s')
                
        elif key == ord('s'):
            print("Manual STOP")
            autonomous_mode = False
            send_command('s')
            
        elif key == ord('b'):
            print("Background captured!")
            # Set the *current frame* as the background
            background_frame = frame.copy() 

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()