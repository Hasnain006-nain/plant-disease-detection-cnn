"""
Prediction script for Plant Disease Detection
Load a trained model and predict disease from a plant leaf image
"""

import numpy as np
import pickle
import cv2
import keras
from keras.models import load_model
from keras.utils import img_to_array
import argparse
import os

default_image_size = tuple((256, 256))

def convert_image_to_array(image_path):
    """Convert image to array for prediction"""
    try:
        image = cv2.imread(image_path)
        if image is not None:
            image = cv2.resize(image, default_image_size)   
            return img_to_array(image)
        else:
            return None
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

def predict_disease(image_path, model_path='models/plant_disease_model.h5', 
                   label_path='models/label_transform.pkl'):
    """Predict plant disease from image"""
    
    # Check if files exist
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    
    if not os.path.exists(label_path):
        print(f"Error: Label file not found at {label_path}")
        return None
    
    if not os.path.exists(image_path):
        print(f"Error: Image file not found at {image_path}")
        return None
    
    # Load model and label encoder
    print("[INFO] Loading model...")
    model = load_model(model_path)
    label_binarizer = pickle.load(open(label_path, 'rb'))
    
    # Load and preprocess image
    print(f"[INFO] Processing image: {image_path}")
    image = convert_image_to_array(image_path)
    
    if image is None:
        print("Error: Could not process image")
        return None
    
    # Normalize and reshape
    image = np.array(image, dtype=np.float32) / 255.0
    image = np.expand_dims(image, axis=0)
    
    # Predict
    prediction = model.predict(image)
    predicted_class_idx = np.argmax(prediction)
    confidence = prediction[0][predicted_class_idx] * 100
    
    predicted_label = label_binarizer.classes_[predicted_class_idx]
    
    print(f"\n[RESULT]")
    print(f"Predicted Disease: {predicted_label}")
    print(f"Confidence: {confidence:.2f}%")
    
    # Show top 3 predictions
    print(f"\nTop 3 Predictions:")
    top_3_idx = np.argsort(prediction[0])[-3:][::-1]
    for idx in top_3_idx:
        print(f"  {label_binarizer.classes_[idx]}: {prediction[0][idx]*100:.2f}%")
    
    return predicted_label, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Predict plant disease from image')
    parser.add_argument('--image', type=str, required=True, 
                       help='Path to the plant leaf image')
    parser.add_argument('--model', type=str, default='models/plant_disease_model.h5',
                       help='Path to the trained model')
    parser.add_argument('--labels', type=str, default='models/label_transform.pkl',
                       help='Path to the label encoder')
    
    args = parser.parse_args()
    
    predict_disease(args.image, args.model, args.labels)
