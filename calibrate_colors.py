#!/usr/bin/env python3
import cv2
import numpy as np

# Configuration
STREAM_URL = "http://192.0.0.4:8080a/video"

# Default HSV ranges
LOWER_FRONT_COLOR = np.array([35, 100, 100])  # Green
UPPER_FRONT_COLOR = np.array([85, 255, 255])
LOWER_BACK_COLOR = np.array([100, 150, 100])  # Blue
UPPER_BACK_COLOR = np.array([130, 255, 255])

# Trackbar variables
hsv_values = {
    'front_h_min': 35, 'front_h_max': 85,
    'front_s_min': 100, 'front_s_max': 255,
    'front_v_min': 100, 'front_v_max': 255,
    'back_h_min': 100, 'back_h_max': 130,
    'back_s_min': 150, 'back_s_max': 255,
    'back_v_min': 100, 'back_v_max': 255
}

def nothing(val):
    pass

def create_trackbars():
    """Create trackbars for HSV adjustment"""
    cv2.namedWindow('Controls')
    
    # Front marker (green) trackbars
    cv2.createTrackbar('Front H Min', 'Controls', hsv_values['front_h_min'], 179, nothing)
    cv2.createTrackbar('Front H Max', 'Controls', hsv_values['front_h_max'], 179, nothing)
    cv2.createTrackbar('Front S Min', 'Controls', hsv_values['front_s_min'], 255, nothing)
    cv2.createTrackbar('Front S Max', 'Controls', hsv_values['front_s_max'], 255, nothing)
    cv2.createTrackbar('Front V Min', 'Controls', hsv_values['front_v_min'], 255, nothing)
    cv2.createTrackbar('Front V Max', 'Controls', hsv_values['front_v_max'], 255, nothing)
    
    # Back marker (blue) trackbars
    cv2.createTrackbar('Back H Min', 'Controls', hsv_values['back_h_min'], 179, nothing)
    cv2.createTrackbar('Back H Max', 'Controls', hsv_values['back_h_max'], 179, nothing)
    cv2.createTrackbar('Back S Min', 'Controls', hsv_values['back_s_min'], 255, nothing)
    cv2.createTrackbar('Back S Max', 'Controls', hsv_values['back_s_max'], 255, nothing)
    cv2.createTrackbar('Back V Min', 'Controls', hsv_values['back_v_min'], 255, nothing)
    cv2.createTrackbar('Back V Max', 'Controls', hsv_values['back_v_max'], 255, nothing)

def get_trackbar_values():
    """Get current trackbar values"""
    return {
        'front_h_min': cv2.getTrackbarPos('Front H Min', 'Controls'),
        'front_h_max': cv2.getTrackbarPos('Front H Max', 'Controls'),
        'front_s_min': cv2.getTrackbarPos('Front S Min', 'Controls'),
        'front_s_max': cv2.getTrackbarPos('Front S Max', 'Controls'),
        'front_v_min': cv2.getTrackbarPos('Front V Min', 'Controls'),
        'front_v_max': cv2.getTrackbarPos('Front V Max', 'Controls'),
        'back_h_min': cv2.getTrackbarPos('Back H Min', 'Controls'),
        'back_h_max': cv2.getTrackbarPos('Back H Max', 'Controls'),
        'back_s_min': cv2.getTrackbarPos('Back S Min', 'Controls'),
        'back_s_max': cv2.getTrackbarPos('Back S Max', 'Controls'),
        'back_v_min': cv2.getTrackbarPos('Back V Min', 'Controls'),
        'back_v_max': cv2.getTrackbarPos('Back V Max', 'Controls')
    }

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
                return (cx, cy), mask
    return None, mask

def main():
    print("HSV Color Calibration Tool")
    print("==========================")
    print("Instructions:")
    print("1. Place your robot with colored markers in view")
    print("2. Adjust the trackbars until both markers are detected")
    print("3. Press 'p' to print the final HSV values")
    print("4. Press 'q' to quit")
    print()
    
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"ERROR: Could not open video stream at {STREAM_URL}")
        return
    
    print("✓ Camera connected!")
    create_trackbars()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Get current trackbar values
        values = get_trackbar_values()
        
        # Create HSV ranges
        lower_front = np.array([values['front_h_min'], values['front_s_min'], values['front_v_min']])
        upper_front = np.array([values['front_h_max'], values['front_s_max'], values['front_v_max']])
        lower_back = np.array([values['back_h_min'], values['back_s_min'], values['back_v_min']])
        upper_back = np.array([values['back_h_max'], values['back_s_max'], values['back_v_max']])
        
        # Find markers
        front_pos, front_mask = find_color_centroid(frame, hsv, lower_front, upper_front)
        back_pos, back_mask = find_color_centroid(frame, hsv, lower_back, upper_back)
        
        # Draw markers
        if front_pos:
            cv2.circle(frame, front_pos, 15, (0, 255, 0), 3)
            cv2.putText(frame, "FRONT", (front_pos[0]+20, front_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if back_pos:
            cv2.circle(frame, back_pos, 15, (255, 0, 0), 3)
            cv2.putText(frame, "BACK", (back_pos[0]+20, back_pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        if front_pos and back_pos:
            cv2.line(frame, back_pos, front_pos, (255, 255, 0), 3)
            cv2.putText(frame, "BOTH DETECTED!", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Show status
        status = f"Front: {'✓' if front_pos else '✗'}  Back: {'✓' if back_pos else '✗'}"
        cv2.putText(frame, status, (20, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frames
        cv2.imshow("Camera", frame)
        cv2.imshow("Front Mask", front_mask)
        cv2.imshow("Back Mask", back_mask)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            print("\n=== CALIBRATED HSV VALUES ===")
            print(f"LOWER_FRONT_COLOR = np.array([{values['front_h_min']}, {values['front_s_min']}, {values['front_v_min']}])")
            print(f"UPPER_FRONT_COLOR = np.array([{values['front_h_max']}, {values['front_s_max']}, {values['front_v_max']}])")
            print(f"LOWER_BACK_COLOR = np.array([{values['back_h_min']}, {values['back_s_min']}, {values['back_v_min']}])")
            print(f"UPPER_BACK_COLOR = np.array([{values['back_h_max']}, {values['back_s_max']}, {values['back_v_max']}])")
            print("Copy these values to your brain.py file!\n")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
