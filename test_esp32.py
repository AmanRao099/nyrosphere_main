#!/usr/bin/env python3
import requests
import time

# ESP32 configuration from brain.py
ESP32_IP = "10.159.170.86"
esp32_url = f"http://{ESP32_IP}/cmd"

def test_esp32_connection():
    """Test if ESP32 is reachable and responding"""
    print(f"Testing ESP32 connection at {ESP32_IP}")
    
    try:
        # Try a simple ping-like request
        response = requests.get(f"http://{ESP32_IP}/", timeout=5)
        print(f"✓ ESP32 is reachable! Status code: {response.status_code}")
        print(f"Response: {response.text[:100]}...")
        return True
    except requests.exceptions.ConnectTimeout:
        print("✗ Connection timeout - ESP32 might be offline or IP is wrong")
        return False
    except requests.exceptions.ConnectionError:
        print("✗ Connection error - ESP32 is not reachable")
        return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_command_sending():
    """Test sending movement commands to ESP32"""
    print("\nTesting command sending...")
    
    commands = ['f', 'b', 'l', 'r', 's']
    command_names = ['forward', 'backward', 'left', 'right', 'stop']
    
    for cmd, name in zip(commands, command_names):
        try:
            print(f"Sending {name} command ({cmd})...")
            response = requests.get(f"{esp32_url}?d={cmd}", timeout=2)
            print(f"  ✓ Response: {response.status_code} - {response.text}")
            time.sleep(1)  # Wait between commands
        except Exception as e:
            print(f"  ✗ Failed to send {name}: {e}")

if __name__ == "__main__":
    print("ESP32 Connection Test")
    print("====================")
    
    if test_esp32_connection():
        test_command_sending()
    else:
        print("\nSuggestions:")
        print("1. Check if ESP32 is powered on")
        print("2. Verify the IP address is correct")
        print("3. Make sure you're on the same network")
        print("4. Check ESP32 Serial Monitor for actual IP")
