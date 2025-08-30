# Real-Time Static Hand Gesture Recognition



---

### 1. Technology Justification

This project is built upon a selection of industry-standard, open-source libraries chosen for their performance, reliability, and suitability for real-time computer vision applications. The core design philosophy was to leverage a highly efficient tool for hand detection and to implement a robust, rules-based algorithm for gesture classification.

| Technology Chosen | Purpose and Rationale |
| :--- | :--- |
| **MediaPipe Hands** | This library was selected for its proven ability to perform real-time, accurate hand landmark detection. As a pre-trained, lightweight solution, it efficiently extracts 21 key anatomical landmarks on a standard CPU, providing the precise data necessary for gesture recognition without requiring extensive model training or large computational resources. |
| **OpenCV (`cv2`)** | OpenCV serves as the foundation for the application's video processing. Its reliable and efficient functions for capturing live video from a webcam and displaying the output are essential for a smooth user experience. It also provides the `cv2.VideoWriter` class, which was utilized to implement the automatic demo recording feature. |
| **Python** | Python's rich ecosystem of computer vision and machine learning libraries makes it an ideal language for developing this application. Its clear and concise syntax allowed for a clean implementation of the gesture logic and overall project structure. |

### 2. Gesture Logic Explanation

The methodology for gesture classification is based on analyzing the 21 key landmarks provided by MediaPipe. The core idea is to determine if each finger is "extended" or "bent" by comparing the relative distances between its joints. This approach is superior to simple coordinate-based checks, as it is robust to variations in hand orientation, size, and camera angle.

A helper function, `is_finger_extended()`, calculates a ratio based on the distances between a finger's joints. A high ratio indicates an extended finger, while a low ratio indicates a bent finger.

The final gesture is then determined by a simple boolean check of the state of each finger:

* **Open Palm:** All five fingers are extended.
* **Fist:** All fingers are detected as bent (not extended).
* **Peace Sign (V-sign):** Exactly two specific fingers (the index and middle) are extended, while the others are bent. The logic checks for a specific count of two extended fingers.
* **Thumbs Up:** The thumb is extended, while all other fingers are bent.

This logical hierarchy provides a clear, reliable, and interpretable method for gesture recognition.

### 3. Setup and Execution Instructions

#### **Prerequisites**
- Python 3.7 or higher
- A standard webcam

#### **Installation**
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/syedsami1/hand_gesture_recognition.git
    cd hand_gesture_recognition
    ```
2.  **Create and activate a virtual environment** (recommended):
    ```bash
    python -m venv venv
    # On Windows
    .\venv\Scripts\activate
    # On macOS/Linux
    source venv/bin/activate
    ```
3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

#### **Execution**
Run the main script from the project's root directory:
```bash
python main.py
