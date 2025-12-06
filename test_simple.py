#!/usr/bin/env python3
import cv2
import numpy as np
import requests
import time

# Configuration from brain.py
ESP32_IP = "10.159.170.86"
STREAM_URL = "http://192.0.0.4:8080a/video"

# Color tracking values (HSV)
LOWER_FRONT_COLOR = np.array([35, 100, 100])
UPPER_FRONT_COLOR = np.array([85, 255, 255])
LOWER_BACK_COLOR = np.array([100, 150, 100])
UPPER_BACK_COLOR = np.array([130, 255, 255])

esp32_url = f"http://{ESP32_IP}/cmd"

def send_command(command):
    """Send command to ESP32"""
    try:
        requests.get(f"{esp32_url}?d={command}", timeout=0.5)
        print(f"✓ Sent command: {command}")
        return True
    except requests.exceptions.RequestException as e:
        print(f"✗ Error sending command: {e}")
        return False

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
    print("Testing simplified robot movement...")
    print("1. Testing camera stream connection...")
    
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"✗ ERROR: Could not open video stream at {STREAM_URL}")
        print("Please check the URL and ensure the IP Webcam app is running.")
        return
    
    print("✓ Camera stream connected!")
    print("2. Testing color detection and movement...")
    print("\nControls:")
    print("- Make sure your robot has green and blue markers")
    print("- Press 'q' to quit")
    print("- Commands will be sent automatically when robot is detected")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("✗ Failed to grab frame")
            break
            
        frame_count += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Find robot markers
        front_pos = find_color_centroid(frame, hsv, LOWER_FRONT_COLOR, UPPER_FRONT_COLOR)
        back_pos = find_color_centroid(frame, hsv, LOWER_BACK_COLOR, UPPER_BACK_COLOR)
        
        # Visual feedback
        status_text = []
        
        if front_pos:
            cv2.circle(frame, front_pos, 10, (0, 255, 0), 2)
            cv2.putText(frame, "FRONT", (front_pos[0]+15, front_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            status_text.append("Front marker detected")
        else:
            status_text.append("Front marker NOT detected")
            
        if back_pos:
            cv2.circle(frame, back_pos, 10, (255, 0, 0), 2)
            cv2.putText(frame, "BACK", (back_pos[0]+15, back_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            status_text.append("Back marker detected")
        else:
            status_text.append("Back marker NOT detected")
        
        # If both markers detected, send movement command
        if front_pos and back_pos:
            # Draw line between markers
            cv2.line(frame, back_pos, front_pos, (255, 255, 0), 2)
            
            # Send forward command every 30 frames (about once per second at 30fps)
            if frame_count % 30 == 0:
                success = send_command('f')
                if success:
                    status_text.append("Command SENT: Forward")
                else:
                    status_text.append("Command FAILED")
        else:
            # Send stop command if robot not detected
            if frame_count % 30 == 0:
                success = send_command('s')
                if success:
                    status_text.append("Command SENT: Stop")
                else:
                    status_text.append("Command FAILED")
        
        # Display status
        y_offset = 30
        for i, text in enumerate(status_text):
            cv2.putText(frame, text, (10, y_offset + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        cv2.imshow("Robot Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quitting...")
            send_command('s')
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
