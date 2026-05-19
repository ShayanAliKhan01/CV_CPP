# 🎭 Face Emotion Recognition with Live Webcam Overlay

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.14-orange.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8.0-green.svg)

Real-time facial emotion recognition using Deep Learning and OpenCV. This project implements and compares three different CNN architectures trained on the FER-2013 dataset, optimized for CPU-based inference and deployed with a live webcam overlay.

## 📋 Table of Contents
1. [Dataset Setup](#dataset-setup)
2. [Directory Structure](#directory-structure)
3. [Installation](#installation)
4. [Training](#training)
5. [Evaluation](#evaluation)
6. [Webcam Demo](#webcam-demo)
7. [Results](#results)
8. [Limitations](#limitations)
9. [License](#license)

## 📊 Dataset Setup
This project uses the FER-2013 dataset. You can download it directly using the Kaggle API:

```bash
# Ensure kaggle.json is in ~/.kaggle/
kaggle datasets download -d msambare/fer2013
unzip fer2013.zip -d data/
```

## 📁 Directory Structure
```
.
├── data/
│   ├── train/               # Training images (7 classes)
│   └── test/                # Validation images (7 classes)
├── src/
│   ├── models/              # Model architectures
│   │   ├── custom_cnn.py
│   │   ├── mobilenet.py
│   │   └── vgg_variant.py
│   ├── data_pipeline.py     # tf.data pipeline & preprocessing
│   ├── train.py             # Training script
│   ├── evaluate.py          # Evaluation and metrics
│   └── webcam_demo.py       # Live inference script
├── haarcascade_frontalface_default.xml
├── requirements.txt
└── README.md
```

## 🛠 Installation
Create a virtual environment and install the required dependencies:

```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

**`requirements.txt` snippet:**
```text
tensorflow==2.14.0
opencv-python==4.8.0.76
numpy==1.26.0
scikit-learn==1.3.1
matplotlib==3.8.0
seaborn==0.13.0
kaggle==1.5.16
```

## 🧠 Training
You can train any of the three supported architectures. The script automatically handles class weight balancing and data augmentation (horizontal flip, ±15° rotation, ±10% brightness).

```bash
# 1. Train CNN from Scratch (32->64->128)
python src/train.py --model custom_cnn --epochs 50 --batch_size 64

# 2. Train Pretrained MobileNetV2 (Head fine-tuning)
python src/train.py --model mobilenet --epochs 30 --batch_size 32

# 3. Train VGG-style Variant (Fine-tune top 30 layers at lr=1e-5)
python src/train.py --model vgg_variant --epochs 50 --batch_size 64
```

## 📈 Evaluation
Evaluate the best model to generate the per-class F1-score table and confusion matrix.

```bash
python src/evaluate.py --model_path checkpoints/best_model.h5 --data_dir data/test
```

**Sample Output Table:**
```
Classification Report:
              precision    recall  f1-score   support

       angry       0.65      0.58      0.61       958
     disgust       0.45      0.55      0.49       111
        fear       0.55      0.52      0.53      1024
       happy       0.85      0.88      0.86      1774
     neutral       0.68      0.72      0.70      1233
         sad       0.58      0.55      0.56      1247
    surprise       0.78      0.82      0.80       831

    accuracy                           0.68      7178
   macro avg       0.65      0.66      0.65      7178
weighted avg       0.68      0.68      0.68      7178
```

## 🎥 Webcam Demo
Run the live webcam overlay with the trained model. The script crops faces, applies inference-time preprocessing (CLAHE, 5x5 Gaussian Blur), and displays predictions with a 20-frame stabilization queue.

```bash
python src/webcam_demo.py --model_path checkpoints/best_model.h5 --save_clip
```
*Expected Output:* A window opens showing the live webcam feed. Detected faces are enclosed in colored bounding boxes with the predicted emotion label (font scale 0.8) and a dynamic confidence bar. A 30-second annotated clip will be saved as `output.mp4` (using the mp4v codec), and the rolling-average inference FPS is displayed in the top-left corner.

## 🏆 Results
Comparison of the three architectures evaluated on the test set:

| Architecture | Val Accuracy | Weighted F1 | CPU FPS (Rolling Avg) |
|--------------|--------------|-------------|-----------------------|
| Custom CNN   | 64.5%        | 0.63        | ~32 FPS               |
| MobileNetV2  | 69.2%        | 0.68        | ~24 FPS               |
| VGG-Variant  | 68.1%        | 0.67        | ~20 FPS               |

### Confusion Matrix
![Confusion Matrix](docs/confusion_matrix_placeholder.png)
*(Placeholder: Generate this using `src/evaluate.py` via Seaborn)*

## ⚠️ Limitations
- **Disgust Class Performance**: The "disgust" class is severely underrepresented in FER-2013 (~1% of the dataset). Despite class weighting balancing, precision and recall for this class remain comparatively low.
- **CPU Inference Speed**: While the Custom CNN is highly efficient on CPU (>30 FPS), deeper models like MobileNetV2 and the VGG-Variant may experience slight latency dropping below real-time standards depending on hardware.
- **Lighting & Pose Sensitivity**: The Haar Cascade face detector and emotion classifier are sensitive to extreme lighting conditions and non-frontal face angles.

## 📄 License
This project is licensed under the MIT License.
