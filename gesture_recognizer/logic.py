import math
import mediapipe as mp

def get_distance(p1, p2):
    """
    Calculates the Euclidean distance between two 3D points.
    """
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2)

def is_finger_extended(landmarks, tip_id, pip_id, mcp_id):
    """
    Checks if a finger is extended by comparing the distance of its tip
    to its base (MCP) against the distance from its PIP to its MCP.
    """
    tip_to_mcp_dist = get_distance(landmarks[tip_id], landmarks[mcp_id])
    pip_to_mcp_dist = get_distance(landmarks[pip_id], landmarks[mcp_id])
    
    # Use a conservative ratio. If the tip-to-base distance is > 1.3 times the
    # second-joint-to-base distance, it is considered extended.
    return tip_to_mcp_dist > (pip_to_mcp_dist * 1.3)

def get_gesture(landmarks):
    """
    Classifies a hand gesture based on the positions of its landmarks.
    """
    lm_list = landmarks.landmark
    
    # Check the extended state of each finger using the robust function
    is_thumb_extended = get_distance(lm_list[mp.solutions.hands.HandLandmark.THUMB_TIP], lm_list[mp.solutions.hands.HandLandmark.THUMB_IP]) > 0.05
    is_index_extended = is_finger_extended(lm_list, mp.solutions.hands.HandLandmark.INDEX_FINGER_TIP, mp.solutions.hands.HandLandmark.INDEX_FINGER_PIP, mp.solutions.hands.HandLandmark.INDEX_FINGER_MCP)
    is_middle_extended = is_finger_extended(lm_list, mp.solutions.hands.HandLandmark.MIDDLE_FINGER_TIP, mp.solutions.hands.HandLandmark.MIDDLE_FINGER_PIP, mp.solutions.hands.HandLandmark.MIDDLE_FINGER_MCP)
    is_ring_extended = is_finger_extended(lm_list, mp.solutions.hands.HandLandmark.RING_FINGER_TIP, mp.solutions.hands.HandLandmark.RING_FINGER_PIP, mp.solutions.hands.HandLandmark.RING_FINGER_MCP)
    is_pinky_extended = is_finger_extended(lm_list, mp.solutions.hands.HandLandmark.PINKY_TIP, mp.solutions.hands.HandLandmark.PINKY_PIP, mp.solutions.hands.HandLandmark.PINKY_MCP)
    
    # Use simple boolean counts for more reliable gesture detection
    extended_fingers = [is_index_extended, is_middle_extended, is_ring_extended, is_pinky_extended]
    num_extended_fingers = sum(extended_fingers)
    
    # 1. Peace Sign (V-sign)
    # The most unique gesture. Check for exactly two fingers extended.
    if num_extended_fingers == 2 and is_index_extended and is_middle_extended:
        return "Peace Sign"
    
    # 2. Thumbs Up
    # Exactly one finger extended (the thumb). We'll check for this first as it is a common simple gesture.
    if num_extended_fingers == 0 and is_thumb_extended:
        return "Thumbs Up"

    # 3. Open Palm
    # All fingers are extended.
    if is_thumb_extended and num_extended_fingers == 4:
        return "Open Palm"
        
    # 4. Fist
    # No fingers are extended.
    if not is_thumb_extended and num_extended_fingers == 0:
        return "Fist"

    # If none of the above conditions are met
    return "Unknown"