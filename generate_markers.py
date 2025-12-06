#!/usr/bin/env python3
"""
ArUco Marker Generator
Creates printable ArUco markers for robot tracking
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_aruco_marker(marker_id, marker_size=200, save_path=None):
    """Generate and display ArUco marker"""
    # Create ArUco dictionary
    aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_6X6_250)
    
    # Generate marker
    marker_img = cv2.aruco.drawMarker(aruco_dict, marker_id, marker_size)
    
    # Save if path provided
    if save_path:
        cv2.imwrite(save_path, marker_img)
        print(f"✅ Saved marker {marker_id} to {save_path}")
    
    return marker_img

def create_robot_markers():
    """Create markers for robot tracking"""
    print("🎯 Generating ArUco markers for robot tracking...")
    
    # Generate front marker (ID 0)
    front_marker = generate_aruco_marker(0, 200, "robot_front_marker.png")
    
    # Generate back marker (ID 1) 
    back_marker = generate_aruco_marker(1, 200, "robot_back_marker.png")
    
    # Create a combined image showing both markers
    combined = np.hstack([front_marker, np.ones((200, 50), dtype=np.uint8)*255, back_marker])
    cv2.imwrite("robot_markers_combined.png", combined)
    
    # Display instructions
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    axes[0].imshow(front_marker, cmap='gray')
    axes[0].set_title('FRONT MARKER (ID: 0)\nPlace on robot front', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    axes[1].imshow(back_marker, cmap='gray')
    axes[1].set_title('BACK MARKER (ID: 1)\nPlace on robot back', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig('robot_markers_instructions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n📝 INSTRUCTIONS:")
    print("1. Print the generated marker images")
    print("2. Cut out the markers")
    print("3. Attach marker ID 0 to the FRONT of your robot")
    print("4. Attach marker ID 1 to the BACK of your robot")
    print("5. Make sure markers are clearly visible to the camera")
    print("6. Run the AI navigation system")

def test_marker_detection():
    """Test ArUco marker detection with webcam"""
    print("🔍 Testing ArUco marker detection...")
    print("Hold up printed markers to your camera")
    print("Press 'q' to quit")
    
    cap = cv2.VideoCapture(0)  # Use default webcam
    aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_6X6_250)
    aruco_params = cv2.aruco.DetectorParameters_create()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=aruco_params)
        
        if ids is not None:
            # Draw detected markers
            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
            
            for i, marker_id in enumerate(ids.flatten()):
                corner = corners[i][0]
                center_x = int(np.mean(corner[:, 0]))
                center_y = int(np.mean(corner[:, 1]))
                
                if marker_id == 0:
                    cv2.putText(frame, "FRONT", (center_x-30, center_y-30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                elif marker_id == 1:
                    cv2.putText(frame, "BACK", (center_x-25, center_y-30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        cv2.imshow("ArUco Detection Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def main():
    print("🎯 ArUco Marker Generator for Robot Tracking")
    print("=============================================")
    
    while True:
        print("\nOptions:")
        print("1. Generate robot markers")
        print("2. Test marker detection")
        print("3. Exit")
        
        choice = input("Choose option (1-3): ").strip()
        
        if choice == '1':
            create_robot_markers()
        elif choice == '2':
            test_marker_detection()
        elif choice == '3':
            print("👋 Goodbye!")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
