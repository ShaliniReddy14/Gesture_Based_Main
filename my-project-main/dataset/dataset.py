# -*- coding: utf-8 -*-
"""
Created on Wed Dec 18 10:09:53 2024

@author: Tulasi
"""

import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
cap = cv2.VideoCapture(0)

data = []
labels = []

print("Press keys 1, 2, 3, or 4 to label gestures in real-time.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip frame horizontally
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame for hand landmarks
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            # Extract normalized landmarks
            landmarks = [
                (lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark
            ]
            data.append(landmarks)

            # Display landmarks
            mp.solutions.drawing_utils.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

    # Show the frame
    cv2.imshow('Gesture Capture', frame)

    # Label the gesture with a key press
    key = cv2.waitKey(1)
    if key in [ord('1'), ord('2'), ord('3'), ord('4')]:
        labels.append(int(chr(key)))

    # Break the loop with ESC key
    if key == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

# Save data and labels
data = np.array(data)
labels = np.array(labels)
np.save('gesture_data.npy', data)
np.save('gesture_labels.npy', labels)
