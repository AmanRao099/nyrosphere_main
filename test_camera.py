#!/usr/bin/env python3
"""
Camera Connection Tester
Tests different camera URL formats and helps diagnose connection issues
"""

import cv2
import requests
import time

def test_camera_urls():
    """Test different camera URL formats"""
    print("🔍 Testing Camera Connection...")
    
    # Common IP Webcam URL formats
    base_ips = ["192.0.0.2", "192.0.0.4", "192.168.1.100", "10.0.0.100"]
    ports = ["8080", "8081", "4747"]
    paths = ["/video", "a/video", "/shot.jpg", "/mjpg_streamer", "/stream"]
    
    test_urls = []
    
    # Generate different URL combinations
    for ip in base_ips:
        for port in ports:
            for path in paths:
                test_urls.append(f"http://{ip}:{port}{path}")
    
    print(f"Testing {len(test_urls)} different URL combinations...\n")
    
    working_urls = []
    
    for i, url in enumerate(test_urls, 1):
        print(f"[{i:2d}] Testing: {url}")
        
        # Test HTTP connection first
        try:
            response = requests.get(url, timeout=2)
            if response.status_code == 200:
                print(f"    ✅ HTTP OK (Status: {response.status_code})")
                
                # Test OpenCV connection
                cap = cv2.VideoCapture(url)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        print(f"    ✅ OpenCV OK (Frame: {frame.shape})")
                        working_urls.append(url)
                    else:
                        print(f"    ⚠️  OpenCV connected but no frame")
                    cap.release()
                else:
                    print(f"    ❌ OpenCV failed to connect")
            else:
                print(f"    ❌ HTTP Error: {response.status_code}")
                
        except requests.exceptions.ConnectTimeout:
            print(f"    ❌ Connection timeout")
        except requests.exceptions.ConnectionError:
            print(f"    ❌ Connection refused")
        except Exception as e:
            print(f"    ❌ Error: {e}")
    
    print(f"\n{'='*50}")
    if working_urls:
        print(f"✅ Found {len(working_urls)} working camera URL(s):")
        for url in working_urls:
            print(f"   {url}")
        print(f"\nUpdate your STREAM_URL to one of these working URLs!")
    else:
        print("❌ No working camera URLs found!")
        print("\nTroubleshooting steps:")
        print("1. Make sure your phone/camera is on the same WiFi network")
        print("2. Check the IP Webcam app is running and streaming")
        print("3. Try accessing the camera URL in your web browser first")
        print("4. Check if your firewall is blocking the connection")
        print("5. Try restarting the IP Webcam app")

def test_specific_url(url):
    """Test a specific URL in detail"""
    print(f"🔍 Detailed test for: {url}")
    print("-" * 50)
    
    # Test HTTP connection
    print("1. Testing HTTP connection...")
    try:
        response = requests.get(url, timeout=5)
        print(f"   Status Code: {response.status_code}")
        print(f"   Content Type: {response.headers.get('content-type', 'Unknown')}")
        print(f"   Content Length: {len(response.content)} bytes")
        if response.status_code == 200:
            print("   ✅ HTTP connection successful")
        else:
            print("   ❌ HTTP connection failed")
            return False
    except Exception as e:
        print(f"   ❌ HTTP Error: {e}")
        return False
    
    # Test OpenCV connection
    print("\n2. Testing OpenCV connection...")
    cap = cv2.VideoCapture(url)
    if cap.isOpened():
        print("   ✅ OpenCV opened the stream")
        
        # Try to read frames
        for i in range(5):
            ret, frame = cap.read()
            if ret and frame is not None:
                print(f"   ✅ Frame {i+1}: {frame.shape} - Success")
                
                # Show first frame
                if i == 0:
                    cv2.imshow("Camera Test", frame)
                    cv2.waitKey(1000)  # Show for 1 second
                    cv2.destroyAllWindows()
            else:
                print(f"   ❌ Frame {i+1}: Failed to read")
                break
        
        cap.release()
        return True
    else:
        print("   ❌ OpenCV failed to open the stream")
        return False

def main():
    print("📹 Camera Connection Diagnostic Tool")
    print("=" * 40)
    
    while True:
        print("\nOptions:")
        print("1. Test common camera URLs automatically")
        print("2. Test a specific URL")
        print("3. Exit")
        
        choice = input("\nChoose option (1-3): ").strip()
        
        if choice == '1':
            test_camera_urls()
        elif choice == '2':
            url = input("Enter camera URL: ").strip()
            if url:
                test_specific_url(url)
        elif choice == '3':
            print("👋 Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
