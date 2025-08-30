import cv2
import sys
import os
import datetime

# Add the parent directory to the system path to allow imports from gesture_recognizer
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gesture_recognizer.detector import HandDetector
from gesture_recognizer.logic import get_gesture

def main():
    """
    Main function to run the real-time hand gesture recognition application.
    This version includes a feature to record a demo video.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Initialize the hand detector
    hand_detector = HandDetector()

    # ---- Video Recording Setup ----
    is_recording = False
    video_writer = None
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = 20  # You can adjust this value
    
    print("Application started. Press 'q' to exit.")
    print("Press 'r' to toggle video recording.")

    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        # Flip the frame horizontally for a natural mirror-like view
        frame = cv2.flip(frame, 1)

        # Process the frame and get hand landmarks
        landmarks = hand_detector.find_landmarks(frame)
        gesture = "No Hand Detected"

        # If landmarks are found, proceed with gesture recognition
        if landmarks:
            # Classify the gesture
            gesture = get_gesture(landmarks)
            
            # Draw landmarks on the frame for visual feedback
            hand_detector.draw_landmarks(frame, landmarks)
        
        # Overlay the recognized gesture text on the frame
        cv2.putText(frame, f"Gesture: {gesture}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # ----- NEW: Recording Indicator and Logic -----
        if is_recording:
            # Draw a red circle to indicate recording is in progress
            cv2.circle(frame, (frame_width - 30, 30), 10, (0, 0, 255), -1)
            # Write the current frame to the video file
            video_writer.write(frame)

        # Display the output frame
        cv2.imshow("Hand Gesture Recognition", frame)

        # ----- NEW: Key Press Handling for Recording -----
        key = cv2.waitKey(1) & 0xFF
        
        # Toggle recording with the 'r' key
        if key == ord('r'):
            if not is_recording:
                # Start recording
                is_recording = True
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                output_filename = f"demo_{timestamp}.mp4"
                fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 file
                video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (frame_width, frame_height))
                print(f"Recording started. Press 'r' to stop.")
            else:
                # Stop recording
                is_recording = False
                if video_writer is not None:
                    video_writer.release()
                    print(f"Recording stopped. Video saved as '{output_filename}'.")

        # Break the loop when 'q' key is pressed
        if key == ord('q'):
            break

    # Release the webcam and destroy all windows
    cap.release()
    cv2.destroyAllWindows()
    hand_detector.close()

    # Ensure the video writer is released if recording was still in progress
    if is_recording and video_writer is not None:
        video_writer.release()
        print(f"Recording stopped automatically. Video saved as '{output_filename}'.")

if __name__ == "__main__":
    main()