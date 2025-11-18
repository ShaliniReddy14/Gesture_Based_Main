# -*- coding: utf-8 -*-
"""
Created on Wed mar 18 10:37:06 2025

@author: manisha
"""
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load preprocessed data
data = np.load('dataset/preprocessed_data.npy')
labels = np.load('dataset/preprocessed_labels.npy')

# Convert labels to one-hot encoding
labels = tf.keras.utils.to_categorical(labels - 1, num_classes=4)  # Digits are 1-4

# Split the dataset
X_train, X_val, y_train, y_val = train_test_split(data, labels, test_size=0.2, random_state=42)

# Define the model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(data.shape[1],)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(4, activation='softmax')  # 4 classes for digits 1-4
])

# Compile the model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train the model
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=100, batch_size=32)
model.save("gesture_model.keras")