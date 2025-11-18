import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# Load the trained model
model = load_model('gesture_model1.h5')  # Replace with your saved model file

# Define normalize_landmarks function
def normalize_landmarks(landmarks):
    wrist_x, wrist_y, wrist_z = landmarks[0]
    normalized_landmarks = [
        ((lm[0] - wrist_x), (lm[1] - wrist_y), (lm[2] - wrist_z)) for lm in landmarks
    ]
    max_distance = max(np.linalg.norm(np.array(lm)) for lm in normalized_landmarks)
    return [(lm[0] / max_distance, lm[1] / max_distance, lm[2] / max_distance) for lm in normalized_landmarks]

# Function to zoom image
def zoom_image(image, zoom_factor=1.5):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, 0, zoom_factor)
    zoomed_image = cv2.warpAffine(image, M, (width, height))
    return zoomed_image

# Function to rotate image
def rotate_image(image, angle=45):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    rotated_image = cv2.warpAffine(image, M, (width, height))
    return rotated_image
def zoom_image(image, zoom_factor=1.5):
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    M = cv2.getRotationMatrix2D(center, 0, zoom_factor)
    zoomed_image = cv2.warpAffine(image, M, (width, height))
    return zoomed_image

# Function to blur image
def blur_image(image, ksize=(15, 15)):
    blurred_image = cv2.GaussianBlur(image, ksize, 0)
    return blurred_image

# Function to flip image
def flip_image(image):
    flipped_image = cv2.flip(image, 1)
    return flipped_image

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()

# Load the X-ray image (replace with the path to your image)
xray_image = cv2.imread(r'C:\Users\manikanta\Downloads\xray_image.jpg')  # Replace with your X-ray image file
if xray_image is None:
    print("Error: X-ray image not found.")
    exit()

# Resize the original X-ray image to a smaller size (for example, 640x480)
xray_image = cv2.resize(xray_image, (640, 480))

print("Show a gesture and see the prediction in real-time. Press ESC to exit.")

while True:
    # Process the frame from the webcam (just to get landmarks for prediction)
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame horizontally for better visualization
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame
    result = hands.process(rgb_frame)
    prediction_text = ""

    # Set the image to the original X-ray initially
    transformed_image = xray_image.copy()

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            landmarks = [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark]
            print("Landmarks:", landmarks)  # Print the landmarks for debugging

            # Normalize the landmarks
            normalized_landmarks = normalize_landmarks(landmarks)
            input_data = np.array(normalized_landmarks).flatten().reshape(1, -1)

            # Predict gesture
            prediction = model.predict(input_data)
            predicted_class = np.argmax(prediction) + 1  # Assuming 1-4 class labels
            prediction_text = f"Predicted Gesture: {predicted_class}"

            # Apply transformations based on the predicted class
            if predicted_class == 1:
                transformed_image = xray_image.copy()  # Show original image for prediction 1
            elif predicted_class == 2:
                transformed_image = zoom_image(xray_image, ksize=(15, 15))  # Apply blur for prediction 2
            elif predicted_class == 3:
                transformed_image = rotate_image(xray_image, angle=45)  # Apply rotation for prediction 3
            elif predicted_class == 4:
                transformed_image = flip_image(xray_image)  # Apply flip for prediction 4

    # Resize the transformed image to a smaller size (for example, 640x480)
    transformed_image = cv2.resize(transformed_image, (640, 480))

    # Display prediction text on transformed image
    if prediction_text:
        cv2.putText(transformed_image, prediction_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

    # Show the transformed X-ray image
    cv2.imshow('Transformed X-ray Image', transformed_image)

    # Exit on ESC key
    if cv2.waitKey(1) == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
