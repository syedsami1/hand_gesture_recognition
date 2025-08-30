import cv2
import mediapipe as mp

class HandDetector:
    """
    A class to detect hands and extract landmarks using MediaPipe.
    """
    def __init__(self, mode=False, max_hands=1, detection_con=0.5, track_con=0.5):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def find_landmarks(self, frame):
        """
        Processes a frame to find hand landmarks.
        Returns the landmark object if a hand is detected, otherwise None.
        """
        # Convert the BGR image to RGB for MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the image and get the results
        results = self.hands.process(image_rgb)
        
        if results.multi_hand_landmarks:
            # We are configured to detect only one hand, so we return the first one
            return results.multi_hand_landmarks[0]
        else:
            return None

    def draw_landmarks(self, frame, landmarks):
        """
        Draws the detected hand landmarks on the frame.
        """
        self.mp_drawing.draw_landmarks(
            frame,
            landmarks,
            self.mp_hands.HAND_CONNECTIONS,
            self.mp_drawing_styles.get_default_hand_landmarks_style(),
            self.mp_drawing_styles.get_default_hand_connections_style()
        )
    
    def close(self):
        """
        Releases the MediaPipe hands object.
        """
        self.hands.close()