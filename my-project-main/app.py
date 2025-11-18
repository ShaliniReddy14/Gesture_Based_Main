from flask import Flask, render_template, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model
import threading

app = Flask(__name__)

# Load the trained model
model = load_model(r'C:\Users\manikanta\Downloads\gesture_project\my-project-main\backend\gesture_model.keras')

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Flag to control the webcam thread
webcam_active = False

# Define normalize_landmarks function
def normalize_landmarks(landmarks):
    wrist_x, wrist_y, wrist_z = landmarks[0]
    normalized_landmarks = [
        ((lm[0] - wrist_x), (lm[1] - wrist_y), (lm[2] - wrist_z)) for lm in landmarks
    ]
    max_distance = max(np.linalg.norm(np.array(lm)) for lm in normalized_landmarks)
    return [(lm[0] / max_distance, lm[1] / max_distance, lm[2] / max_distance) for lm in normalized_landmarks]

# Transformation functions
def zoom_image(image, zoom_factor=1.2):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, 0, zoom_factor)
    return cv2.warpAffine(image, M, (width, height))

def rotate_image(image, angle=45):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    return cv2.warpAffine(image, M, (width, height))

def blur_image(image, ksize=(15, 15)):
    return cv2.GaussianBlur(image, ksize, 0)

def flip_image(image):
    return cv2.flip(image, 1)

# Function to process frame and apply transformations
def process_frame(frame, xray_image):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)
    transformed_image = xray_image.copy()
    prediction_text = ""

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
            normalized_landmarks = normalize_landmarks(landmarks)
            input_data = np.array(normalized_landmarks).flatten().reshape(1, -1)
            prediction = model.predict(input_data)
            predicted_class = np.argmax(prediction) + 1  # Assuming 1-4 class labels
            prediction_text = f"Predicted Gesture: {predicted_class}"

            # Apply transformations
            if predicted_class == 1:
                transformed_image = zoom_image(xray_image, zoom_factor=1.2)
            elif predicted_class == 2:
                transformed_image = rotate_image(xray_image, angle=45)
            elif predicted_class == 3:
                transformed_image = blur_image(xray_image, ksize=(15, 15))
            elif predicted_class == 4:
                transformed_image = flip_image(xray_image)

    # Add prediction text to the transformed image
    font = cv2.FONT_HERSHEY_SIMPLEX
    position = (10, 30)
    font_scale = 1
    color = (255, 255, 255)
    thickness = 2
    cv2.putText(transformed_image, prediction_text, position, font, font_scale, color, thickness, cv2.LINE_AA)

    return transformed_image

# Load the X-ray image
xray_image = cv2.imread(r'C:\Users\manikanta\Downloads\xray_image.jpg')
if xray_image is None:
    raise FileNotFoundError("Error: X-ray image not found.")

# Thread to run webcam
def run_webcam():
    global webcam_active
    cap = cv2.VideoCapture(0)

    # Desired width and height for resizing the output
    output_width = 640
    output_height = 480

    while webcam_active:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        transformed_image = process_frame(frame, xray_image)

        # Resize the output image to the desired dimensions
        resized_image = cv2.resize(transformed_image, (output_width, output_height))

        # Display the resized frame in a new OpenCV window
        cv2.imshow("Webcam Feed", resized_image)

        # Close the webcam feed when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            webcam_active = False
            break

    cap.release()
    cv2.destroyAllWindows()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    global webcam_active
    if not webcam_active:
        webcam_active = True
        thread = threading.Thread(target=run_webcam)
        thread.start()
    return jsonify({"status": "Camera started"})

@app.route('/stop_camera', methods=['POST'])
def stop_camera():
    global webcam_active
    webcam_active = False
    return jsonify({"status": "Camera stopped"})

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False,port=5001)
