# Plant Disease Detection - Setup & Run Instructions

## ✅ System Status

**Training Status**: ✅ RUNNING (Started successfully)
- Model: CNN with 13.4M parameters
- Dataset: 900 images (100 per class) from 9 disease categories
- Image Size: 128x128 pixels
- Batch Size: 16
- Epochs: 25
- Current Progress: Training in progress...

## 📦 Installation Complete

All required libraries have been installed:
- ✅ TensorFlow 2.16.1
- ✅ Keras 3.12.0
- ✅ NumPy 1.26.4
- ✅ OpenCV 4.8.1.78
- ✅ Scikit-learn
- ✅ Matplotlib
- ✅ Pillow

## 🚀 How to Run

### 1. Train the Model

```bash
python Plant-Disease-Identification-using-CNN-master\train_model.py
```

**Training Details:**
- Duration: ~25-30 minutes (25 epochs)
- Output: Trained model saved to `Plant-Disease-Identification-using-CNN-master/models/plant_disease_model.h5`
- Label encoder saved to `Plant-Disease-Identification-using-CNN-master/models/label_transform.pkl`
- Training plots saved to `Plant-Disease-Identification-using-CNN-master/models/training_history.png`

### 2. Make Predictions

After training completes, use the prediction script:

```bash
python predict.py --image path/to/your/plant_image.jpg
```

**Example:**
```bash
python predict.py --image archive/PlantVillage/Tomato_Early_blight/sample.jpg
```

## 📊 Dataset Information

**Location**: `archive/PlantVillage/`

**9 Disease Categories:**
1. Pepper Bell - Bacterial Spot
2. Pepper Bell - Healthy
3. Potato - Early Blight
4. Potato - Late Blight
5. Potato - Healthy
6. Tomato - Bacterial Spot
7. Tomato - Early Blight
8. Tomato - Late Blight
9. Tomato - Leaf Mold

**Training Set**: 720 images (80%)
**Test Set**: 180 images (20%)

## 🏗️ Model Architecture

```
Input (128x128x3)
    ↓
Conv Block 1: 32 filters → ReLU → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv Block 2: 64 filters x2 → ReLU → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Conv Block 3: 128 filters x2 → ReLU → BatchNorm → MaxPool → Dropout(0.25)
    ↓
Flatten → Dense(1024) → ReLU → BatchNorm → Dropout(0.5)
    ↓
Output: Dense(9) → Softmax
```

**Total Parameters**: 13,400,969 (51.12 MB)

## 📁 Project Structure

```
Plant-Disease-Identification-using-CNN-master/
├── train_model.py              # Main training script
├── predict.py                  # Prediction script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── LICENSE                     # MIT License
├── models/                     # Generated after training
│   ├── plant_disease_model.h5 # Trained model
│   ├── label_transform.pkl    # Label encoder
│   └── training_history.png   # Training plots
└── archive/
    └── PlantVillage/          # Dataset
        ├── Pepper__bell___Bacterial_spot/
        ├── Pepper__bell___healthy/
        ├── Potato___Early_blight/
        └── ...
```

## 🔧 Troubleshooting

### Memory Issues
If you encounter memory errors:
1. Reduce `MAX_IMAGES_PER_CLASS` in `train_model.py` (currently 100)
2. Reduce `BS` (batch size) from 16 to 8
3. Reduce image size from 128x128 to 64x64

### TensorFlow Warnings
The oneDNN warnings are normal and can be ignored. They indicate CPU optimizations are enabled.

## 📈 Expected Results

- **Training Accuracy**: ~95%+
- **Validation Accuracy**: ~85-90%
- **Training Time**: 25-30 minutes on CPU

## 🎯 Next Steps

1. ✅ Wait for training to complete (monitor progress in terminal)
2. ✅ Check `models/training_history.png` for training curves
3. ✅ Test predictions with sample images
4. ✅ Evaluate model performance on test set

## 📝 Notes

- Model uses data augmentation (rotation, shift, zoom, flip) for better generalization
- Dropout layers prevent overfitting
- BatchNormalization speeds up training and improves stability
- Adam optimizer with learning rate decay for optimal convergence

## 🆘 Support

For issues or questions:
1. Check the README.md for detailed documentation
2. Review training logs for error messages
3. Ensure all dependencies are installed correctly
4. Verify dataset path is correct

---

**Status**: System is ready and training is in progress! 🚀
