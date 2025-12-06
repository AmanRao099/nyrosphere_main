#!/usr/bin/env python3
import cv2
import numpy as np

# Configuration
STREAM_URL = "http://192.0.0.4:8080a/video"

def mouse_callback(event, x, y, flags, param):
    """Mouse callback to get HSV values of clicked pixels"""
    if event == cv2.EVENT_LBUTTONDOWN:
        frame, hsv = param
        if x < frame.shape[1] and y < frame.shape[0]:
            bgr = frame[y, x]
            hsv_val = hsv[y, x]
            print(f"Clicked at ({x}, {y})")
            print(f"  BGR: {bgr}")
            print(f"  HSV: {hsv_val}")
            print(f"  H={hsv_val[0]}, S={hsv_val[1]}, V={hsv_val[2]}")
            print(f"  Suggested range: H({max(0, hsv_val[0]-10)}-{min(179, hsv_val[0]+10)}), S({max(0, hsv_val[1]-50)}-255), V({max(0, hsv_val[2]-50)}-255)")
            print("-" * 50)

def main():
    print("HSV Color Picker Tool")
    print("====================")
    print("Instructions:")
    print("1. Click on your green marker to see its HSV values")
    print("2. Click on your blue marker to see its HSV values")
    print("3. Use the suggested ranges in your main script")
    print("4. Press 'q' to quit")
    print("5. Current HSV ranges in brain_enhanced.py:")
    print("   Front (Green): H=35-85, S=100-255, V=100-255")
    print("   Back (Blue):   H=100-130, S=150-255, V=100-255")
    print()
    
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"ERROR: Could not open video stream at {STREAM_URL}")
        return
    
    print("✓ Camera connected! Click on colored markers to see HSV values.")
    
    # Create windows
    cv2.namedWindow("Camera")
    cv2.namedWindow("HSV")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Set mouse callback with current frame data
        cv2.setMouseCallback("Camera", mouse_callback, (frame, hsv))
        
        # Add instructions on frame
        cv2.putText(frame, "Click on markers to see HSV values", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Look for GREEN and BLUE markers", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show current detection masks
        # Front marker (green) mask
        lower_front = np.array([35, 100, 100])
        upper_front = np.array([85, 255, 255])
        front_mask = cv2.inRange(hsv, lower_front, upper_front)
        
        # Back marker (blue) mask  
        lower_back = np.array([100, 150, 100])
        upper_back = np.array([130, 255, 255])
        back_mask = cv2.inRange(hsv, lower_back, upper_back)
        
        # Combine masks for visualization
        combined_mask = cv2.bitwise_or(front_mask, back_mask)
        
        # Apply masks to show what's being detected
        detected = cv2.bitwise_and(frame, frame, mask=combined_mask)
        
        cv2.imshow("Camera", frame)
        cv2.imshow("HSV", hsv)
        cv2.imshow("Current Detection", detected)
        cv2.imshow("Front Mask (Green)", front_mask)
        cv2.imshow("Back Mask (Blue)", back_mask)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
