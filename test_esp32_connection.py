#!/usr/bin/env python3
"""
ESP32-CAM Connection Tester
This script helps diagnose connection issues with your ESP32-CAM
"""

import requests
import socket
import subprocess
import sys

def test_ping(ip):
    """Test if the ESP32-CAM responds to ping"""
    try:
        # Use ping command (works on macOS/Linux)
        result = subprocess.run(['ping', '-c', '3', ip], 
                              capture_output=True, text=True, timeout=10)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False

def test_http_connection(url):
    """Test HTTP connection to ESP32-CAM"""
    try:
        response = requests.get(url, timeout=5)
        return True, response.status_code, response.text[:200]
    except requests.exceptions.RequestException as e:
        return False, None, str(e)

def scan_network_for_esp32():
    """Scan local network for ESP32-CAM devices"""
    print("Scanning local network for ESP32-CAM devices...")
    # Get local IP range
    try:
        # Get local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        
        # Extract network prefix (assumes /24 subnet)
        network_prefix = '.'.join(local_ip.split('.')[:-1])
        print(f"Scanning network: {network_prefix}.1-254")
        
        found_devices = []
        for i in range(1, 255):
            ip = f"{network_prefix}.{i}"
            try:
                response = requests.get(f"http://{ip}", timeout=1)
                if "ESP32" in response.text or "CAM" in response.text:
                    found_devices.append(ip)
                    print(f"Found potential ESP32-CAM at: {ip}")
            except:
                pass
        
        return found_devices
    except Exception as e:
        print(f"Network scan failed: {e}")
        return []

def main():
    # Default ESP32-CAM IP from your script
    esp32_ip = "10.159.170.209"
    base_url = f"http://{esp32_ip}"
    stream_url = f"{base_url}/stream"
    
    print("ESP32-CAM Connection Diagnostic Tool")
    print("=" * 40)
    
    print(f"\n1. Testing ping to {esp32_ip}...")
    if test_ping(esp32_ip):
        print("✅ Ping successful - ESP32-CAM is reachable")
    else:
        print("❌ Ping failed - ESP32-CAM may be offline or IP incorrect")
    
    print(f"\n2. Testing HTTP connection to {base_url}...")
    success, status_code, content = test_http_connection(base_url)
    if success:
        print(f"✅ HTTP connection successful (Status: {status_code})")
        print(f"Response preview: {content}")
    else:
        print(f"❌ HTTP connection failed: {content}")
    
    print(f"\n3. Testing stream endpoint {stream_url}...")
    success, status_code, content = test_http_connection(stream_url)
    if success:
        print(f"✅ Stream endpoint accessible (Status: {status_code})")
    else:
        print(f"❌ Stream endpoint failed: {content}")
    
    print("\n4. Network scan for ESP32-CAM devices...")
    found_devices = scan_network_for_esp32()
    if found_devices:
        print(f"Found {len(found_devices)} potential ESP32-CAM device(s)")
    else:
        print("No ESP32-CAM devices found on local network")
    
    print("\n" + "=" * 40)
    print("Troubleshooting Tips:")
    print("- Ensure ESP32-CAM is powered on")
    print("- Check WiFi connection on ESP32-CAM")
    print("- Verify IP address in Arduino code matches this script")
    print("- Make sure you're on the same WiFi network")
    print("- Try accessing the IP in a web browser first")

if __name__ == "__main__":
    main()
