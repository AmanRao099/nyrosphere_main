#!/usr/bin/env python3
"""
Robust AI Robot Navigation
- Uses YOLO for obstacle detection
- Robust ESP32-CAM handling: VideoCapture, FFMPEG backend, or manual MJPEG parser fallback
- Falls back to laptop camera if ESP32-CAM inaccessible
"""

import cv2
import numpy as np
import requests
import time
import math
from ultralytics import YOLO
from typing import List, Tuple, Optional, Dict, Generator, Any

# --- CONFIGURATION ---
ESP32_IP = "10.159.170.86"
ESP32_CAM_IP = "10.159.170.209"

FORCE_ESP32_CAM = False  # If True, abort if ESP32-CAM not available

CAMERA_URLS = [
    f"http://{ESP32_CAM_IP}/stream",
    f"http://{ESP32_CAM_IP}:81/stream",
    f"http://{ESP32_CAM_IP}/video",
    f"http://{ESP32_CAM_IP}/mjpeg",
    f"http://{ESP32_CAM_IP}/cam.mjpeg",
    0,  # laptop camera
]

# Navigation params
SAFE_DISTANCE = 100
FORWARD_ZONE_HEIGHT = 180
FORWARD_ZONE_WIDTH = 120

# Performance
PROCESS_EVERY_N_FRAMES = 3
YOLO_INPUT_SIZE = 416
MIN_CONFIDENCE = 0.4
MIN_OBSTACLE_SIZE = 1000

# MJPEG parsing constants
JPEG_SOI = b"\xff\xd8"
JPEG_EOI = b"\xff\xd9"


class SimpleAIController:
    def __init__(self):
        print("🧠 Loading YOLO model...")
        self.model = YOLO("yolov8n.pt")
        self.model.model.eval()
        print("✅ YOLO model loaded")

        self.esp32_url = f"http://{ESP32_IP}/cmd"
        self.last_command = ""
        self.last_command_time = 0.0

        self.frame_count = 0
        self.last_obstacles = []
        self.command_history = []

        self.critical_obstacles = [0, 1, 2, 3, 5, 6, 7]
        self.furniture_obstacles = [56, 57, 58, 59, 60]
        self.small_objects = [39, 41, 63, 64, 65, 66, 67]
        self.obstacle_classes = {
            "critical": self.critical_obstacles,
            "furniture": self.furniture_obstacles,
            "small": self.small_objects,
        }
        self.class_names = self.model.names

        # runtime flags
        self.using_esp32_cam = False
        self.camera_source_url = None

    # ---------------- Camera connection helpers ----------------
    def _try_opencv(self, url: Any, backend: Optional[int] = None) -> Optional[cv2.VideoCapture]:
        """Try to open a cv2.VideoCapture. Return cap if opened and returns frame, else None."""
        try:
            if url == 0:
                cap = cv2.VideoCapture(0) if backend is None else cv2.VideoCapture(0, backend)
            else:
                cap = cv2.VideoCapture(str(url)) if backend is None else cv2.VideoCapture(str(url), backend)
            if not cap or not cap.isOpened():
                try:
                    cap.release()
                except Exception:
                    pass
                return None

            # quick test read
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            time.sleep(0.5)
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
            else:
                try:
                    cap.release()
                except Exception:
                    pass
                return None
        except Exception:
            return None

    def _mjpeg_frame_generator(self, url: str, reconnect_delay: float = 1.0) -> Generator[np.ndarray, None, None]:
        """Generator that yields frames from an MJPEG HTTP stream. Reconnects on errors."""
        session = None
        while True:
            try:
                session = requests.Session()
                resp = session.get(url, stream=True, timeout=8)
                if resp.status_code != 200:
                    resp.close()
                    session.close()
                    raise RuntimeError(f"HTTP {resp.status_code}")

                buffer = b""
                for chunk in resp.iter_content(chunk_size=1024):
                    if chunk:
                        buffer += chunk
                        a = buffer.find(JPEG_SOI)
                        b = buffer.find(JPEG_EOI)
                        if a != -1 and b != -1 and b > a:
                            jpg = buffer[a : b + 2]
                            buffer = buffer[b + 2 :]
                            np_img = np.frombuffer(jpg, dtype=np.uint8)
                            frame = cv2.imdecode(np_img, cv2.IMREAD_COLOR)
                            if frame is not None:
                                yield frame
                            else:
                                # continue reading
                                continue
                # stream ended normally -> try reconnect
                try:
                    resp.close()
                except Exception:
                    pass
            except Exception as e:
                # print minimal reconnect info and retry
                print(f"   ⚠️ MJPEG stream error: {e}. Reconnecting in {reconnect_delay}s...")
                try:
                    if session:
                        session.close()
                except Exception:
                    pass
                time.sleep(reconnect_delay)
                reconnect_delay = min(reconnect_delay * 1.5, 8.0)
                continue

    def connect_camera(self, urls=CAMERA_URLS) -> Tuple[Optional[Any], str]:
        """
        Try to connect to camera. Returns (source, mode)
        - mode 'cv2' => source is cv2.VideoCapture
        - mode 'mjpeg' => source is generator (yielding frames)
        - mode 'local' => source is cv2.VideoCapture(0)
        """
        # If forced ESP32-CAM, try only esp32 URLs
        try_urls = []
        if FORCE_ESP32_CAM:
            # only prioritize the first esp cam URL
            try_urls = [u for u in urls if isinstance(u, str) and ESP32_CAM_IP in str(u)]
        else:
            try_urls = urls[:]  # try everything

        for url in try_urls:
            print(f"🔍 Trying camera URL: {url}")

            if url == 0:
                # laptop camera
                cap = self._try_opencv(0)
                if cap:
                    self.using_esp32_cam = False
                    self.camera_source_url = "local"
                    print("   ✅ Using local laptop camera (cv2)")
                    return cap, "cv2"
                else:
                    print("   ❌ Local camera failed")
                    continue

            # If this is an ESP32 URL, quickly test HTTP reachability
            if isinstance(url, str) and ESP32_CAM_IP in url:
                try:
                    r = requests.get(f"http://{ESP32_CAM_IP}/", timeout=3)
                    print(f"   📡 ESP32-CAM reachable: HTTP {r.status_code}")
                except Exception as e:
                    print(f"   ⚠️ ESP32-CAM HTTP probe failed: {e}")
                    if FORCE_ESP32_CAM:
                        print("   🚫 FORCE_ESP32_CAM is set and camera not reachable -> abort")
                        return None, ""
                    continue

            # Method A: plain OpenCV
            cap = self._try_opencv(url)
            if cap:
                self.using_esp32_cam = isinstance(url, str) and ESP32_CAM_IP in url
                self.camera_source_url = url
                print("   ✅ OpenCV VideoCapture succeeded")
                return cap, "cv2"

            # Method B: try FFMPEG backend if available
            try:
                cap = self._try_opencv(url, backend=cv2.CAP_FFMPEG)
                if cap:
                    self.using_esp32_cam = isinstance(url, str) and ESP32_CAM_IP in url
                    self.camera_source_url = url
                    print("   ✅ OpenCV (FFMPEG) succeeded")
                    return cap, "cv2"
            except Exception:
                pass

            # Method C: manual MJPEG parser fallback
            try:
                print("   ℹ️ Falling back to manual MJPEG parser")
                gen = self._mjpeg_frame_generator(url)
                # test generator by pulling 1 frame with timeout
                start = time.time()
                timeout = 6.0
                frame = None
                while time.time() - start < timeout:
                    try:
                        frame = next(gen)
                        if frame is not None:
                            break
                    except StopIteration:
                        break
                    except Exception:
                        # small sleep and continue
                        time.sleep(0.1)
                if frame is not None:
                    # create a generator that yields the first frame already captured then continues with gen
                    def chained_gen(first, g):
                        yield first
                        for f in g:
                            yield f

                    chained = chained_gen(frame, gen)
                    self.using_esp32_cam = isinstance(url, str) and ESP32_CAM_IP in url
                    self.camera_source_url = url
                    print("   ✅ Manual MJPEG parser succeeded")
                    return chained, "mjpeg"
                else:
                    print("   ❌ Manual MJPEG parser failed to retrieve frame")
            except Exception as e:
                print(f"   ❌ MJPEG parser exception: {e}")
                continue

        # If we reach here, no camera succeeded
        return None, ""

    # ---------------- Movement commands ----------------
    def send_command(self, command: str) -> bool:
        now = time.time()
        if command != self.last_command or (now - self.last_command_time > 0.4):
            try:
                resp = requests.get(f"{self.esp32_url}?d={command}", timeout=2.0)
                self.last_command = command
                self.last_command_time = now
                print(f"🎮 Sent {command} -> HTTP {resp.status_code}")
                return True
            except requests.exceptions.RequestException as e:
                print(f"❌ Command failed: {e}")
                return False
        return True

    # ---------------- Detection & Decision (unchanged logic) ----------------
    def detect_obstacles(self, frame) -> List[Dict]:
        h, w = frame.shape[:2]
        scale = 1.0
        if w > YOLO_INPUT_SIZE:
            scale = YOLO_INPUT_SIZE / w
            new_w, new_h = int(w * scale), int(h * scale)
            resized_frame = cv2.resize(frame, (new_w, new_h))
        else:
            resized_frame = frame

        results = self.model(resized_frame, verbose=False, imgsz=YOLO_INPUT_SIZE)
        obstacles: List[Dict] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                try:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    cls = int(box.cls[0].cpu().numpy())
                except Exception:
                    continue

                x1, y1, x2, y2 = x1 / scale, y1 / scale, x2 / scale, y2 / scale
                area = (x2 - x1) * (y2 - y1)
                priority = self._get_obstacle_priority(cls)

                if conf > MIN_CONFIDENCE and area > MIN_OBSTACLE_SIZE and priority > 0:
                    obstacles.append(
                        {
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "center": (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                            "confidence": conf,
                            "name": self.class_names.get(cls, str(cls)),
                            "area": area,
                            "priority": priority,
                        }
                    )
        obstacles.sort(key=lambda x: x["priority"], reverse=True)
        return obstacles

    def _get_obstacle_priority(self, cls: int) -> int:
        if cls in self.obstacle_classes["critical"]:
            return 3
        if cls in self.obstacle_classes["furniture"]:
            return 2
        if cls in self.obstacle_classes["small"]:
            return 1
        return 0

    def check_forward_path(self, frame, obstacles: List[Dict]) -> Tuple[bool, str]:
        frame_height, frame_width = frame.shape[:2]
        zone_bottom = frame_height - 30
        zone_top = zone_bottom - FORWARD_ZONE_HEIGHT
        zone_left = (frame_width - FORWARD_ZONE_WIDTH) // 2
        zone_right = zone_left + FORWARD_ZONE_WIDTH

        critical_obstacles = []
        other_obstacles = []
        for obstacle in obstacles:
            cx, cy = obstacle["center"]
            if zone_left <= cx <= zone_right and zone_top <= cy <= zone_bottom:
                if obstacle["priority"] >= 3:
                    critical_obstacles.append(obstacle)
                else:
                    other_obstacles.append(obstacle)

        if critical_obstacles:
            ahead = critical_obstacles
        elif other_obstacles:
            ahead = other_obstacles
        else:
            return True, "f"

        left_weight = right_weight = 0.0
        for obs in ahead:
            cx = obs["center"][0]
            weight = obs["priority"] * (obs["area"] / 10000.0)
            if cx < frame_width * 0.4:
                left_weight += weight
            elif cx > frame_width * 0.6:
                right_weight += weight
            else:
                left_weight += weight * 0.5
                right_weight += weight * 0.5

        if left_weight < right_weight * 0.8:
            return False, "l"
        elif right_weight < left_weight * 0.8:
            return False, "r"
        else:
            return False, "b"

    def analyze_global_obstacles(self, frame, obstacles: List[Dict]) -> str:
        if not obstacles:
            return "f"
        fh, fw = frame.shape[:2]
        left_weight = right_weight = center_weight = 0.0
        for obs in obstacles:
            cx, cy = obs["center"]
            if cy > fh // 3:
                weight = obs["priority"] * (obs["area"] / 5000.0)
                if cx < fw * 0.35:
                    left_weight += weight
                elif cx > fw * 0.65:
                    right_weight += weight
                else:
                    center_weight += weight

        recent = self.command_history[-5:] if len(self.command_history) >= 5 else self.command_history
        left_bias = recent.count("r") * 0.1
        right_bias = recent.count("l") * 0.1
        left_weight -= left_bias
        right_weight -= right_bias

        if center_weight > (left_weight + right_weight) * 0.6:
            if left_weight <= right_weight * 1.2:
                return "l"
            else:
                return "r"
        elif left_weight > right_weight * 1.3:
            return "r"
        elif right_weight > left_weight * 1.3:
            return "l"
        else:
            return "f"

    def draw_debug_overlay(self, frame, obstacles: List[Dict], command: str, path_clear: bool):
        fh, fw = frame.shape[:2]
        zone_bottom = fh - 30
        zone_top = zone_bottom - FORWARD_ZONE_HEIGHT
        zone_left = (fw - FORWARD_ZONE_WIDTH) // 2
        zone_right = zone_left + FORWARD_ZONE_WIDTH

        zone_color = (0, 255, 0) if path_clear else (0, 0, 255)
        cv2.rectangle(frame, (zone_left, zone_top), (zone_right, zone_bottom), zone_color, 2)
        cv2.putText(frame, "SCAN ZONE", (zone_left, zone_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, zone_color, 1)

        cv2.line(frame, (fw // 3, 0), (fw // 3, fh), (100, 100, 100), 1)
        cv2.line(frame, (2 * fw // 3, 0), (2 * fw // 3, fh), (100, 100, 100), 1)

        priority_colors = {3: (0, 0, 255), 2: (0, 165, 255), 1: (0, 255, 255)}
        for obstacle in obstacles[:10]:
            x1, y1, x2, y2 = obstacle["bbox"]
            color = priority_colors.get(obstacle["priority"], (128, 128, 128))
            thickness = 3 if obstacle["priority"] >= 3 else 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            cx, cy = obstacle["center"]
            cv2.circle(frame, (cx, cy), 5 + obstacle["priority"] * 3, color, -1)
            label = f"{obstacle['name'][:8]}:{obstacle['confidence']:.1f}[P{obstacle['priority']}]"
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

        status_color = (0, 255, 0) if path_clear else (0, 0, 255)
        camera_source = "ESP32-CAM" if getattr(self, "using_esp32_cam", False) else "LOCAL"
        cv2.putText(frame, f"ROBOT AI v2.0 [{camera_source}]: {command.upper()}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f"Frame: {self.frame_count} | Obstacles: {len(obstacles)}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"Path: {'CLEAR' if path_clear else 'BLOCKED'} | Processing: {1 if self.frame_count % PROCESS_EVERY_N_FRAMES == 0 else 0}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

        critical_count = sum(1 for obs in obstacles if obs["priority"] >= 3)
        cv2.putText(frame, f"Critical: {critical_count} | Skip: {PROCESS_EVERY_N_FRAMES-1}/{PROCESS_EVERY_N_FRAMES}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        commands_map = {"f": "Forward", "l": "Turn Left", "r": "Turn Right", "b": "Reverse", "s": "Stop"}
        recent = "".join(self.command_history[-5:]) if self.command_history else ""
        cv2.putText(frame, f"Action: {commands_map.get(command, command)} | History: {recent}", (10, fh - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    # ---------------- Main loop ----------------
    def run(self):
        print("🚀 Starting AI Navigation...")
        print("🔧 Probing ESP32 motor controller...")
        try:
            r = requests.get(f"http://{ESP32_IP}/", timeout=2)
            print(f"✅ Motor ESP reachable: {ESP32_IP} (HTTP {r.status_code})")
        except Exception as e:
            print(f"⚠️ Motor controller unreachable: {e}")

        # Try to connect to camera
        source, mode = self.connect_camera(CAMERA_URLS)
        if source is None:
            print("❌ No camera available. Exiting.")
            return

        print(f"🎯 Camera connected. Mode = {mode}. Source = {self.camera_source_url}")

        autonomous_mode = False
        frame_gen = None
        cap = None

        if mode == "cv2":
            cap = source  # cv2.VideoCapture
        elif mode == "mjpeg":
            frame_gen = source  # generator that yields frames

        reconnect_attempts = 0

        while True:
            try:
                if mode == "cv2":
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        # attempt to recover: small wait and retry, then try reconnect
                        print("⚠️ cv2 read failed; attempting reconnect...")
                        time.sleep(0.5)
                        reconnect_attempts += 1
                        if reconnect_attempts > 5:
                            print("   🔁 Reconnecting camera...")
                            cap.release()
                            source, mode = self.connect_camera(CAMERA_URLS)
                            if source is None:
                                print("   ❌ Reconnect failed, exiting loop")
                                break
                            if mode == "cv2":
                                cap = source
                            elif mode == "mjpeg":
                                frame_gen = source
                                cap = None
                            reconnect_attempts = 0
                        continue
                    reconnect_attempts = 0

                elif mode == "mjpeg":
                    try:
                        frame = next(frame_gen)
                    except Exception as e:
                        print(f"⚠️ MJPEG generator error: {e} - reconnecting...")
                        time.sleep(0.5)
                        source, mode = self.connect_camera(CAMERA_URLS)
                        if source is None:
                            print("   ❌ Could not reconnect camera")
                            break
                        if mode == "cv2":
                            cap = source
                            frame_gen = None
                        else:
                            frame_gen = source
                        continue
                else:
                    # fallback - shouldn't happen
                    print("⚠️ Unknown camera mode, stopping")
                    break

                self.frame_count += 1

                # Process every N frames
                if self.frame_count % PROCESS_EVERY_N_FRAMES == 0:
                    obstacles = self.detect_obstacles(frame)
                    self.last_obstacles = obstacles
                else:
                    obstacles = self.last_obstacles

                # Decide action
                command = "s"
                path_clear = True

                if autonomous_mode:
                    path_clear, immediate_cmd = self.check_forward_path(frame, obstacles)
                    if path_clear:
                        command = "f"
                    else:
                        command = self.analyze_global_obstacles(frame, obstacles)

                    self.command_history.append(command)
                    if len(self.command_history) > 20:
                        self.command_history.pop(0)

                    self.send_command(command)

                    if self.frame_count % 60 == 0:
                        top = [f"{o['name']}({o['priority']})" for o in obstacles[:5]]
                        print(f"🧭 Frame {self.frame_count}: Obstacles: {len(obstacles)}, Command: {command}, Path:{'Clear' if path_clear else 'Blocked'}")
                        if top:
                            print("   Top:", ", ".join(top))

                # overlay and display
                self.draw_debug_overlay(frame, obstacles, command, path_clear)
                title = "ESP32-CAM Robot Vision" if self.using_esp32_cam else "AI Robot Navigation"
                cv2.imshow(title, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("👋 Quitting...")
                    self.send_command("s")
                    break
                elif key == ord("a"):
                    autonomous_mode = not autonomous_mode
                    print(f"🤖 Autonomous: {'ON' if autonomous_mode else 'OFF'}")
                    if not autonomous_mode:
                        self.send_command("s")
                elif key == ord("s"):
                    print("🛑 Emergency Stop")
                    autonomous_mode = False
                    self.send_command("s")

            except KeyboardInterrupt:
                print("⌨️ KeyboardInterrupt - shutting down")
                self.send_command("s")
                break
            except Exception as e:
                print(f"🔥 Unexpected error in main loop: {e}")
                time.sleep(0.5)
                continue

        # cleanup
        try:
            if cap:
                cap.release()
        except Exception:
            pass
        cv2.destroyAllWindows()


def main():
    print("🚀 OPTIMIZED AI Robot Navigation System")
    controller = SimpleAIController()
    controller.run()


if __name__ == "__main__":
    main()
