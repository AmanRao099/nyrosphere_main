#!/usr/bin/env python3
"""
YOLO Object Detection Test
Quick test to verify YOLO is detecting objects properly
"""

import cv2
import numpy as np
from ultralytics import YOLO
import time

# Configuration
STREAM_URL = "http://192.0.0.4:8080a/video"

def test_yolo_detection():
    print("🧪 Testing YOLO Object Detection...")
    
    # Load YOLO model
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n.pt')
    print("✅ Model loaded")
    
    # Connect to camera
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        print(f"❌ Cannot connect to camera: {STREAM_URL}")
        return
    
    print("✅ Camera connected")
    print("\nDetection Test Running...")
    print("Press 'q' to quit, 'p' to print all detections")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            continue
            
        frame_count += 1
        
        # Run YOLO detection
        results = model(frame, verbose=False)
        
        # Process results
        all_detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    class_name = model.names[cls]
                    
                    all_detections.append({
                        'class': class_name,
                        'confidence': conf,
                        'bbox': (int(x1), int(y1), int(x2), int(y2))
                    })
                    
                    # Draw all detections (regardless of confidence)
                    if conf > 0.2:  # Very low threshold for testing
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f"{class_name}: {conf:.2f}"
                        cv2.putText(frame, label, (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Display detection count
        detection_text = f"Detections: {len(all_detections)} (Frame: {frame_count})"
        cv2.putText(frame, detection_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Show high confidence detections separately
        high_conf_count = sum(1 for det in all_detections if det['confidence'] > 0.5)
        cv2.putText(frame, f"High Confidence: {high_conf_count}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        
        # Show frame
        cv2.imshow("YOLO Detection Test", frame)
        
        # Print detections every 30 frames
        if frame_count % 30 == 0 and all_detections:
            print(f"\n--- Frame {frame_count} Detections ---")
            for det in all_detections:
                if det['confidence'] > 0.3:
                    print(f"  {det['class']}: {det['confidence']:.3f}")
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('p'):
            print(f"\n=== ALL DETECTIONS (Frame {frame_count}) ===")
            if all_detections:
                for det in sorted(all_detections, key=lambda x: x['confidence'], reverse=True):
                    print(f"{det['class']}: {det['confidence']:.3f} at {det['bbox']}")
            else:
                print("No objects detected!")
            print("=" * 40)
    
    cap.release()
    cv2.destroyAllWindows()
    print("🏁 Test completed")

if __name__ == "__main__":
    test_yolo_detection()
