#!/usr/bin/env python3
"""
Quick ESP32 Network Test
Tests both ESP32 motor controller and ESP32-CAM
"""
import requests
import time

def test_esp32_devices():
    devices = {
        "ESP32 Motor Controller": "10.159.170.86",
        "ESP32-CAM": "10.159.170.209"
    }
    
    print("🔧 ESP32 Device Network Test")
    print("="*40)
    
    for name, ip in devices.items():
        print(f"\n📡 Testing {name} at {ip}...")
        
        # Test basic connectivity
        try:
            response = requests.get(f"http://{ip}/", timeout=5)
            print(f"✅ {name}: HTTP {response.status_code}")
            print(f"   Response headers: {dict(response.headers)}")
        except Exception as e:
            print(f"❌ {name}: {e}")
        
        # Test specific endpoints
        if "CAM" in name:
            try:
                response = requests.get(f"http://{ip}/stream", timeout=5)
                print(f"✅ Video stream: HTTP {response.status_code}")
            except Exception as e:
                print(f"❌ Video stream: {e}")
        else:
            try:
                response = requests.get(f"http://{ip}/cmd?d=s", timeout=5)
                print(f"✅ Command endpoint: HTTP {response.status_code}")
            except Exception as e:
                print(f"❌ Command endpoint: {e}")

if __name__ == "__main__":
    test_esp32_devices()
