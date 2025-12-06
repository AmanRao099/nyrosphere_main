#!/usr/bin/env python3
"""
Test script to verify your brain.py setup is working correctly.
Run this before using the main brain.py script.
"""

import cv2
import numpy as np
import requests
import time

# Test configuration from brain.py
ESP32_IP = "10.159.170.86"  # Same as in brain.py
STREAM_URL = "http://10.159.170.156:8080/video"  # Same as in brain.py

def test_esp32_connection():
    """Test if ESP32 is reachable"""
    print("Testing ESP32 connection...")
    try:
        response = requests.get(f"http://{ESP32_IP}/cmd?d=s", timeout=2)
        if response.status_code == 200:
            print("✅ ESP32 connection successful")
            return True
        else:
            print(f"❌ ESP32 responded with status code: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ ESP32 connection failed: {e}")
        print(f"   Make sure ESP32 is powered on and connected to WiFi")
        print(f"   Check if IP address {ESP32_IP} is correct")
        return False

def test_video_stream():
    """Test if video stream is accessible"""
    print("Testing video stream...")
    try:
        cap = cv2.VideoCapture(STREAM_URL)
        if not cap.isOpened():
            print(f"❌ Could not open video stream at {STREAM_URL}")
            print(f"   Make sure IP Webcam app is running on your phone")
            print(f"   Check if the stream URL {STREAM_URL} is correct")
            return False
        
        ret, frame = cap.read()
        if ret and frame is not None:
            print(f"✅ Video stream working - Frame size: {frame.shape}")
            cap.release()
            return True
        else:
            print("❌ Could not read frame from video stream")
            cap.release()
            return False
            
    except Exception as e:
        print(f"❌ Video stream test failed: {e}")
        return False

def test_color_detection():
    """Test color detection with sample colors"""
    print("Testing color detection...")
    try:
        # Create a test image with colored regions
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Add green region (for front marker)
        cv2.rectangle(test_image, (100, 100), (200, 200), (0, 255, 0), -1)
        
        # Add blue region (for back marker)  
        cv2.rectangle(test_image, (300, 300), (400, 400), (255, 0, 0), -1)
        
        # Convert to HSV
        hsv = cv2.cvtColor(test_image, cv2.COLOR_BGR2HSV)
        
        # Test green detection
        LOWER_FRONT_COLOR = np.array([35, 100, 100])
        UPPER_FRONT_COLOR = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv, LOWER_FRONT_COLOR, UPPER_FRONT_COLOR)
        
        # Test blue detection
        LOWER_BACK_COLOR = np.array([100, 150, 100])
        UPPER_BACK_COLOR = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv, LOWER_BACK_COLOR, UPPER_BACK_COLOR)
        
        if cv2.countNonZero(green_mask) > 0 and cv2.countNonZero(blue_mask) > 0:
            print("✅ Color detection working")
            return True
        else:
            print("❌ Color detection failed")
            return False
            
    except Exception as e:
        print(f"❌ Color detection test failed: {e}")
        return False

def main():
    print("=" * 50)
    print("BRAIN.PY SETUP TEST")
    print("=" * 50)
    
    # Test imports
    print("Testing imports...")
    print("✅ cv2 imported successfully")
    print("✅ numpy imported successfully") 
    print("✅ requests imported successfully")
    print()
    
    # Run tests
    esp32_ok = test_esp32_connection()
    print()
    
    video_ok = test_video_stream()
    print()
    
    color_ok = test_color_detection()
    print()
    
    # Summary
    print("=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    print(f"ESP32 Connection: {'✅ PASS' if esp32_ok else '❌ FAIL'}")
    print(f"Video Stream: {'✅ PASS' if video_ok else '❌ FAIL'}")
    print(f"Color Detection: {'✅ PASS' if color_ok else '❌ FAIL'}")
    print()
    
    if esp32_ok and video_ok and color_ok:
        print("🎉 All tests passed! Your setup is ready.")
        print("You can now run: python brain.py")
    else:
        print("⚠️  Some tests failed. Please fix the issues above before running brain.py")
        print("\nTroubleshooting tips:")
        print("1. Check your WiFi connection")
        print("2. Verify IP addresses in brain.py match your devices")
        print("3. Make sure ESP32 and phone are on the same network")
        print("4. Start IP Webcam app on your phone first")

if __name__ == "__main__":
    main()
