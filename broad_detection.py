#!/usr/bin/env python3
import cv2
import numpy as np

# Configuration
STREAM_URL = "http://192.0.0.4:8080a/video"

# Very broad HSV ranges to catch more colors
BROAD_GREEN_RANGES = [
    # Standard green
    ([35, 50, 50], [85, 255, 255]),
    # Yellowish green  
    ([25, 50, 50], [45, 255, 255]),
    # Bright/fluorescent green
    ([40, 100, 100], [80, 255, 255]),
    # Dark green
    ([35, 50, 20], [85, 255, 150]),
]

BROAD_BLUE_RANGES = [
    # Standard blue
    ([100, 50, 50], [130, 255, 255]),
    # Light blue/cyan
    ([80, 50, 50], [110, 255, 255]),
    # Dark blue
    ([110, 50, 50], [130, 255, 255]),
    # Purple-ish blue
    ([120, 50, 50], [150, 255, 255]),
]

def find_largest_contour(mask):
    """Find the largest contour in a mask"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 100:  # Minimum area
            M = cv2.moments(largest)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                return (cx, cy), cv2.contourArea(largest)
    return None, 0

def main():
    print("Broad Color Detection Test")
    print("=========================")
    print("This will try multiple HSV ranges to find your markers")
    print("Press 'q' to quit")
    
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"ERROR: Could not open video stream at {STREAM_URL}")
        return
    
    print("✓ Camera connected!")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
            
        frame_count += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Test all green ranges
        best_green_pos = None
        best_green_area = 0
        best_green_range = None
        
        for i, (lower, upper) in enumerate(BROAD_GREEN_RANGES):
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            pos, area = find_largest_contour(mask)
            if area > best_green_area:
                best_green_area = area
                best_green_pos = pos
                best_green_range = i
        
        # Test all blue ranges
        best_blue_pos = None
        best_blue_area = 0
        best_blue_range = None
        
        for i, (lower, upper) in enumerate(BROAD_BLUE_RANGES):
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            pos, area = find_largest_contour(mask)
            if area > best_blue_area:
                best_blue_area = area
                best_blue_pos = pos
                best_blue_range = i
        
        # Draw results
        status_lines = []
        
        if best_green_pos:
            cv2.circle(frame, best_green_pos, 20, (0, 255, 0), 3)
            cv2.putText(frame, f"GREEN (Range {best_green_range})", 
                       (best_green_pos[0]+25, best_green_pos[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            status_lines.append(f"✓ Green detected: Range {best_green_range}, Area {int(best_green_area)}")
        else:
            status_lines.append("✗ No green detected")
        
        if best_blue_pos:
            cv2.circle(frame, best_blue_pos, 20, (255, 0, 0), 3)
            cv2.putText(frame, f"BLUE (Range {best_blue_range})", 
                       (best_blue_pos[0]+25, best_blue_pos[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            status_lines.append(f"✓ Blue detected: Range {best_blue_range}, Area {int(best_blue_area)}")
        else:
            status_lines.append("✗ No blue detected")
        
        # Print status every 30 frames
        if frame_count % 30 == 1:
            print(f"\nFrame {frame_count}:")
            for line in status_lines:
                print(f"  {line}")
            if best_green_range is not None:
                lower, upper = BROAD_GREEN_RANGES[best_green_range]
                print(f"  Green range {best_green_range}: {lower} to {upper}")
            if best_blue_range is not None:
                lower, upper = BROAD_BLUE_RANGES[best_blue_range]
                print(f"  Blue range {best_blue_range}: {lower} to {upper}")
        
        # Display status on frame
        y_pos = 30
        for line in status_lines:
            color = (0, 255, 0) if "✓" in line else (0, 0, 255)
            cv2.putText(frame, line, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            y_pos += 30
        
        cv2.imshow("Broad Detection Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    print("\nTest completed!")
    print("If colors were detected, note the range numbers and use those HSV values in your main script.")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
