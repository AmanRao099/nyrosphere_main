#!/usr/bin/env python3
"""
Comprehensive ESP32-CAM Connection Tester
Tests multiple connection methods and provides detailed diagnostics
"""
import cv2
import requests
import time
import socket

def test_network_connectivity(ip):
    """Test basic network connectivity"""
    print(f"🔍 Testing network connectivity to {ip}...")
    
    # Test ping equivalent
    try:
        socket.setdefaulttimeout(3)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((ip, 80))
        print(f"✅ Port 80 is open on {ip}")
        return True
    except socket.error:
        print(f"❌ Cannot connect to port 80 on {ip}")
        return False

def test_http_endpoints(ip):
    """Test various HTTP endpoints"""
    endpoints = [
        "/",
        "/stream", 
        "/video",
        "/mjpeg",
        "/cam.mjpeg",
        "/capture",
        "/jpg"
    ]
    
    print(f"🌐 Testing HTTP endpoints on {ip}...")
    working_endpoints = []
    
    for endpoint in endpoints:
        url = f"http://{ip}{endpoint}"
        try:
            response = requests.get(url, timeout=3, stream=True)
            content_type = response.headers.get('Content-Type', 'Unknown')
            print(f"✅ {endpoint}: HTTP {response.status_code}, Type: {content_type}")
            working_endpoints.append((endpoint, content_type))
            response.close()
        except Exception as e:
            print(f"❌ {endpoint}: {e}")
    
    return working_endpoints

def test_opencv_methods(url):
    """Test different OpenCV connection methods"""
    methods = [
        ("Standard", lambda u: cv2.VideoCapture(u)),
        ("FFMPEG", lambda u: cv2.VideoCapture(u, cv2.CAP_FFMPEG)),
        ("V4L2", lambda u: cv2.VideoCapture(u, cv2.CAP_V4L2)),
        ("GSTREAMER", lambda u: cv2.VideoCapture(u, cv2.CAP_GSTREAMER)),
    ]
    
    print(f"📹 Testing OpenCV connection methods for {url}...")
    
    for method_name, method_func in methods:
        try:
            print(f"   Testing {method_name}...")
            cap = method_func(url)
            
            if cap.isOpened():
                # Try to read a frame
                ret, frame = cap.read()
                if ret and frame is not None:
                    h, w = frame.shape[:2]
                    print(f"   ✅ {method_name}: Success! Frame: {w}x{h}")
                    
                    # Save test frame
                    cv2.imwrite(f'/Users/aman/Documents/brain/test_frame_{method_name.lower()}.jpg', frame)
                    cap.release()
                    return True
                else:
                    print(f"   ⚠️  {method_name}: Opened but no frame")
            else:
                print(f"   ❌ {method_name}: Could not open")
            
            if cap:
                cap.release()
                
        except Exception as e:
            print(f"   ❌ {method_name}: Exception - {e}")
    
    return False

def comprehensive_esp32_cam_test():
    """Run comprehensive ESP32-CAM tests"""
    esp32_cam_ip = "10.159.170.209"
    
    print("🚀 ESP32-CAM Comprehensive Connection Test")
    print("="*50)
    
    # Step 1: Network connectivity
    if not test_network_connectivity(esp32_cam_ip):
        print("\n💡 TROUBLESHOOTING STEPS:")
        print("1. Check ESP32-CAM power supply (stable 5V/2A)")
        print("2. Press reset button on ESP32-CAM")
        print("3. Check serial monitor for WiFi connection status")
        print("4. Verify ESP32-CAM and laptop on same WiFi network")
        print("5. Check router for connected devices")
        return
    
    # Step 2: HTTP endpoints
    working_endpoints = test_http_endpoints(esp32_cam_ip)
    
    if not working_endpoints:
        print("\n⚠️  No HTTP endpoints responding!")
        return
    
    # Step 3: Test OpenCV with working endpoints
    for endpoint, content_type in working_endpoints:
        if 'multipart' in content_type or 'jpeg' in content_type or 'video' in content_type:
            url = f"http://{esp32_cam_ip}{endpoint}"
            print(f"\n🎬 Testing video stream: {url}")
            
            if test_opencv_methods(url):
                print(f"\n🎯 SUCCESS! Working stream found: {url}")
                print(f"   Content-Type: {content_type}")
                print(f"\n✅ Use this URL in your robot code:")
                print(f"   ESP32_CAM_URL = '{url}'")
                return
    
    print("\n❌ No working video streams found")
    print("\n💡 Try accessing these URLs in your browser:")
    for endpoint, content_type in working_endpoints:
        print(f"   http://{esp32_cam_ip}{endpoint}")

if __name__ == "__main__":
    comprehensive_esp32_cam_test()
