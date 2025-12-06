#!/usr/bin/env python3
"""
Test ESP32-CAM connection
"""
import cv2
import requests
import time

def test_esp32cam():
    esp32cam_url = "http://10.159.170.209/stream"
    
    print(f"🔍 Testing ESP32-CAM connection...")
    print(f"URL: {esp32cam_url}")
    
    # Test HTTP connection first
    try:
        print("📡 Testing HTTP connection...")
        response = requests.get(esp32cam_url, timeout=5, stream=True)
        print(f"✅ HTTP Response: {response.status_code}")
        print(f"📄 Headers: {dict(response.headers)}")
        response.close()
    except Exception as e:
        print(f"❌ HTTP connection failed: {e}")
        return False
    
    # Test OpenCV VideoCapture
    try:
        print("📹 Testing OpenCV VideoCapture...")
        cap = cv2.VideoCapture(esp32cam_url)
        
        if cap.isOpened():
            print("✅ VideoCapture opened successfully")
            
            # Try to read a frame
            ret, frame = cap.read()
            if ret and frame is not None:
                h, w = frame.shape[:2]
                print(f"✅ Frame captured successfully: {w}x{h}")
                print("🎯 ESP32-CAM is working!")
                
                # Save a test frame
                cv2.imwrite('/Users/aman/Documents/brain/esp32cam_test.jpg', frame)
                print("📸 Test frame saved as esp32cam_test.jpg")
                
                cap.release()
                return True
            else:
                print("❌ Could not read frame from ESP32-CAM")
                cap.release()
                return False
        else:
            print("❌ Could not open VideoCapture")
            return False
            
    except Exception as e:
        print(f"❌ OpenCV test failed: {e}")
        return False

if __name__ == "__main__":
    test_esp32cam()
