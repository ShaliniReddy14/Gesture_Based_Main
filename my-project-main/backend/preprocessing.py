import numpy as np
import random

# Load collected data
data = np.load('dataset/gesture_data.npy', allow_pickle=True)
labels = np.load('dataset/gesture_labels.npy')

# Ensure data and labels sizes match
if len(data) != len(labels):
    print("Mismatch between data and labels. Trimming to match sizes.")
    data = data[:len(labels)]

# Normalize key points
def normalize_landmarks(landmarks):
    wrist_x, wrist_y, wrist_z = landmarks[0]
    normalized_landmarks = [
        ((lm[0] - wrist_x), (lm[1] - wrist_y), (lm[2] - wrist_z)) for lm in landmarks
    ]
    max_distance = max(np.linalg.norm(np.array(lm)) for lm in normalized_landmarks)
    return [(lm[0] / max_distance, lm[1] / max_distance, lm[2] / max_distance) for lm in normalized_landmarks]

normalized_data = [normalize_landmarks(landmarks) for landmarks in data]

# Flatten the landmarks for model input
flattened_data = [np.array(landmarks).flatten() for landmarks in normalized_data]

# Data Augmentation
def augment_data(landmarks):
    augmented = []
    # Rotation
    for angle in [15, -15]:
        angle_rad = np.deg2rad(angle)
        cos_val, sin_val = np.cos(angle_rad), np.sin(angle_rad)
        rotated = [
            (cos_val * lm[0] - sin_val * lm[1], sin_val * lm[0] + cos_val * lm[1], lm[2])
            for lm in landmarks
        ]
        augmented.append(np.array(rotated).flatten())
    return augmented

augmented_data = []
augmented_labels = []

# Iterate up to the size of labels
for i, landmarks in enumerate(normalized_data[:len(labels)]):
    augmented_data.append(flattened_data[i])
    augmented_labels.append(labels[i])
    augmented_data.extend(augment_data(landmarks))
    augmented_labels.extend([labels[i]] * 2)

# Convert to numpy arrays
augmented_data = np.array(augmented_data)
augmented_labels = np.array(augmented_labels)

# Save preprocessed data
np.save('preprocessed_data.npy', augmented_data)
np.save('preprocessed_labels.npy', augmented_labels)
