import cv2
import requests
import numpy as np
import time

url = "http://10.159.170.209/stream"      # <-- put your ESP32-CAM IP here
bound = b"--frame"                # boundary defined in Arduino code

print(f"Attempting to connect to ESP32-CAM at: {url}")

try:
    # Test connection first with a timeout
    response = requests.get(url.replace('/stream', ''), timeout=5)
    print("ESP32-CAM is reachable!")
except requests.exceptions.RequestException as e:
    print(f"Error: Cannot connect to ESP32-CAM at {url}")
    print(f"Connection error: {e}")
    print("\nPlease check:")
    print("1. ESP32-CAM is powered on and running")
    print("2. ESP32-CAM is connected to WiFi")
    print("3. IP address is correct")
    print("4. You're on the same network as the ESP32-CAM")
    exit(1)

try:
    stream = requests.get(url, stream=True, timeout=10)
except requests.exceptions.RequestException as e:
    print(f"Error connecting to stream: {e}")
    exit(1)

print("Connected to stream successfully! Press 'q' to quit.")

bytes_data = b""
try:
    for chunk in stream.iter_content(chunk_size=1024):
        if chunk:  # Filter out keep-alive chunks
            bytes_data += chunk
            a = bytes_data.find(b"\xff\xd8")     # JPEG start
            b = bytes_data.find(b"\xff\xd9")     # JPEG end

            if a != -1 and b != -1:
                jpg = bytes_data[a:b+2]
                bytes_data = bytes_data[b+2:]

                img = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    cv2.imshow("ESP32-CAM Stream", img)

                if cv2.waitKey(1) == ord("q"):
                    break

except KeyboardInterrupt:
    print("\nStream interrupted by user")
except requests.exceptions.RequestException as e:
    print(f"Stream connection lost: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")

finally:
    cv2.destroyAllWindows()
    print("Cleanup complete")
