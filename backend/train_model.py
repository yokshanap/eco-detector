import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

# Paths
DATASET_DIR = "dataset"       # Subfolders: air/, water/, soil/, plastic/
MODEL_PATH = "pollution_model.h5"

IMG_HEIGHT, IMG_WIDTH = 128, 128
BATCH_SIZE = 1   # small batch for demo

# Data generator
datagen = ImageDataGenerator(rescale=1./255)
train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

# Build CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    tf.keras.layers.Conv2D(16, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(4, activation='softmax')   # 4 classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Train (demo: 5 epochs)
model.fit(train_gen, epochs=5)

# Save model
model.save(MODEL_PATH)
print(f"Model saved as {MODEL_PATH}")


