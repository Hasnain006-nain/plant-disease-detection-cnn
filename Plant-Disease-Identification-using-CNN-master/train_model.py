# -*- coding: utf-8 -*-
"""
Plant Disease Detection Using CNN
Identifies diseases in plant leaves using Convolutional Neural Networks
"""

import numpy as np
import pickle
import cv2
from os import listdir
from sklearn.preprocessing import LabelBinarizer
import keras
from keras.models import Sequential
from keras.layers import BatchNormalization, Conv2D, MaxPooling2D
from keras.layers import Activation, Flatten, Dropout, Dense
from keras import backend as K
from keras.optimizers import Adam
from keras.utils import img_to_array
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Hyperparameters
EPOCHS = 25
INIT_LR = 1e-3
BS = 16  # Reduced batch size for memory
default_image_size = tuple((128, 128))  # Reduced image size for memory
directory_root = 'archive/PlantVillage'
width = 128
height = 128
depth = 3
MAX_IMAGES_PER_CLASS = 100  # Limit images per class

def convert_image_to_array(image_dir):
    """Convert image to numpy array"""
    try:
        image = cv2.imread(image_dir)
        if image is not None:
            image = cv2.resize(image, default_image_size)   
            return img_to_array(image)
        else:
            return np.array([])
    except Exception as e:
        print(f"Error : {e}")
        return None

# Load images and labels
image_list, label_list = [], []

try:
    print("[INFO] Loading images ...")
    
    if not os.path.exists(directory_root):
        raise Exception(f"Dataset directory not found: {directory_root}")
    
    plant_disease_folder_list = listdir(directory_root)
    
    # Remove system files
    plant_disease_folder_list = [folder for folder in plant_disease_folder_list 
                                  if folder != ".DS_Store"]
    
    for plant_disease_folder in plant_disease_folder_list:
        print(f"[INFO] Processing {plant_disease_folder} ...")
        plant_disease_image_list = listdir(f"{directory_root}/{plant_disease_folder}/")
        
        # Remove system files
        plant_disease_image_list = [img for img in plant_disease_image_list 
                                     if img != ".DS_Store"]
        
        # Load images (limit per class for memory management)
        for image in plant_disease_image_list[:MAX_IMAGES_PER_CLASS]:
            image_directory = f"{directory_root}/{plant_disease_folder}/{image}"
            if image_directory.lower().endswith((".jpg", ".jpeg", ".png")):
                img_array = convert_image_to_array(image_directory)
                if img_array is not None and img_array.size > 0:
                    image_list.append(img_array)
                    label_list.append(plant_disease_folder)
    
    print(f"[INFO] Image loading completed. Total images: {len(image_list)}")
    
except Exception as e:
    print(f"Error : {e}")
    exit(1)

if len(image_list) == 0:
    print("[ERROR] No images loaded. Please check dataset path.")
    exit(1)

# Encode labels
label_binarizer = LabelBinarizer()
image_labels = label_binarizer.fit_transform(label_list)

# Save label encoder
os.makedirs('models', exist_ok=True)
pickle.dump(label_binarizer, open('models/label_transform.pkl', 'wb'))
n_classes = len(label_binarizer.classes_)

print(f"[INFO] Number of classes: {n_classes}")
print(f"[INFO] Classes: {label_binarizer.classes_}")

# Normalize images
np_image_list = np.array(image_list, dtype=np.float32) / 255.0

print("[INFO] Splitting data to train and test sets")
x_train, x_test, y_train, y_test = train_test_split(
    np_image_list, image_labels, test_size=0.2, random_state=42
)

# Data augmentation using tf.keras
aug = ImageDataGenerator(
    rotation_range=25, 
    width_shift_range=0.1,
    height_shift_range=0.1, 
    shear_range=0.2, 
    zoom_range=0.2,
    horizontal_flip=True, 
    fill_mode="nearest"
)

# Build CNN model
print("[INFO] Building model...")
model = Sequential()
inputShape = (height, width, depth)
chanDim = -1

if K.image_data_format() == "channels_first":
    inputShape = (depth, height, width)
    chanDim = 1

# First Conv Block
model.add(Conv2D(32, (3, 3), padding="same", input_shape=inputShape))
model.add(Activation("relu"))
model.add(BatchNormalization(axis=chanDim))
model.add(MaxPooling2D(pool_size=(3, 3)))
model.add(Dropout(0.25))

# Second Conv Block
model.add(Conv2D(64, (3, 3), padding="same"))
model.add(Activation("relu"))
model.add(BatchNormalization(axis=chanDim))
model.add(Conv2D(64, (3, 3), padding="same"))
model.add(Activation("relu"))
model.add(BatchNormalization(axis=chanDim))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Third Conv Block
model.add(Conv2D(128, (3, 3), padding="same"))
model.add(Activation("relu"))
model.add(BatchNormalization(axis=chanDim))
model.add(Conv2D(128, (3, 3), padding="same"))
model.add(Activation("relu"))
model.add(BatchNormalization(axis=chanDim))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# Fully Connected Layers
model.add(Flatten())
model.add(Dense(1024))
model.add(Activation("relu"))
model.add(BatchNormalization())
model.add(Dropout(0.5))
model.add(Dense(n_classes))
model.add(Activation("softmax"))

# Compile model
opt = Adam(learning_rate=INIT_LR, decay=INIT_LR / EPOCHS)
model.compile(
    loss="categorical_crossentropy", 
    optimizer=opt,
    metrics=["accuracy"]
)

model.summary()

# Train the network
print("[INFO] Training network...")
history = model.fit(
    aug.flow(x_train, y_train, batch_size=BS),
    validation_data=(x_test, y_test),
    steps_per_epoch=len(x_train) // BS,
    epochs=EPOCHS, 
    verbose=1
)

# Plot training history
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 4))

# Training and validation accuracy
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, 'b', label='Training accuracy')
plt.plot(epochs_range, val_acc, 'r', label='Validation accuracy')
plt.title('Training and Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()

# Training and validation loss
plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, 'b', label='Training loss')
plt.plot(epochs_range, val_loss, 'r', label='Validation loss')
plt.title('Training and Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout()
plt.savefig('models/training_history.png')
print("[INFO] Training history plot saved to models/training_history.png")
plt.show()

# Evaluate model
print("[INFO] Calculating model accuracy...")
scores = model.evaluate(x_test, y_test, verbose=0)
print(f"Test Accuracy: {scores[1]*100:.2f}%")

# Save the model
print("[INFO] Saving model...")
model.save('models/plant_disease_model.h5')
print("[INFO] Model saved to models/plant_disease_model.h5")

print("\n[SUCCESS] Training completed successfully!")
print(f"Model trained on {len(image_list)} images across {n_classes} classes")
print(f"Final Test Accuracy: {scores[1]*100:.2f}%")
