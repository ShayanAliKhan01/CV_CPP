# Face Emotion Recognition - Implementation Plan

This document outlines the ordered phases, technical strategies, and code snippets required to implement the Face Emotion Recognition project using the FER-2013 dataset.

## ⏱️ Phase 1: Data Preparation & Preprocessing (Estimated Effort: 4 hours)
**Goal:** Setup the data pipeline with `tf.data`, handle class imbalance, and implement required preprocessing (CLAHE, resizing).

### Key Tasks
1. Load FER-2013 directory structure (7 classes).
2. Compute class weights to address the "disgust" class imbalance.
3. Build the `tf.data.Dataset` pipeline with augmentations (horizontal flip, ±15° rotation, ±10% brightness).
4. Implement OpenCV CLAHE integration within the TensorFlow pipeline using `tf.numpy_function`.

### Checkpoints
- [ ] Verify `tf.data` yields batches of shape `(batch_size, 48, 48, 1)`.
- [ ] Visualise a single batch to confirm augmentations and CLAHE are applied correctly.
- [ ] Ensure class weights dictionary correctly maps all 7 classes.

### Code Snippet: CLAHE in tf.data Pipeline
```python
import cv2
import tensorflow as tf
import numpy as np

def apply_clahe(image):
    # Image comes in as float32 in [0, 255]. Convert to uint8 for cv2
    img_uint8 = tf.cast(image, tf.uint8).numpy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    # Apply CLAHE
    res = clahe.apply(img_uint8)
    # Return as float32 tensor
    return tf.cast(res, tf.float32)

def tf_apply_clahe(image, label):
    [processed_image] = tf.numpy_function(apply_clahe, [image], [tf.float32])
    processed_image.set_shape((48, 48, 1))
    return processed_image, label
```

## ⏱️ Phase 2: Model Architecture Implementation (Estimated Effort: 5 hours)
**Goal:** Implement the three requested network architectures using Keras Functional API.

### Key Tasks
1. **Custom CNN**: Build the 3-block architecture `[Conv-BN-ReLU-Pool]` (32→64→128) with Global Average Pooling (GAP), `Dense(256)`, and `Dropout(0.5)`.
2. **MobileNetV2**: Implement a `Lambda` layer to convert 1-channel to 3-channel and resize to 96x96. Freeze the base model.
3. **VGG-Variant**: Build the double-conv blocks `[Conv→BN→ReLU→Conv→BN→ReLU→Pool]x3` (64→128→256). Setup fine-tuning for the top 30 layers at `lr=1e-5`.

### Checkpoints
- [ ] Call `model.summary()` on all three architectures.
- [ ] Custom CNN must have an input shape of `(48, 48, 1)`.
- [ ] MobileNetV2 input shape `(48, 48, 1)` -> Lambda -> `(96, 96, 3)`.
- [ ] Verify layer trainability statuses (especially for MobileNetV2 frozen base and VGG top-30).

### Code Snippet: MobileNetV2 1-Ch to 3-Ch Adapter
```python
from tensorflow.keras import layers, applications, Model
import tensorflow as tf

def build_mobilenet_variant():
    inputs = layers.Input(shape=(48, 48, 1))
    
    # 1. Resize to 96x96
    x = layers.Resizing(96, 96)(inputs)
    # 2. Convert 1-channel to 3-channel
    x = layers.Lambda(lambda img: tf.image.grayscale_to_rgb(img))(x)
    # 3. MobileNetV2 preprocessing
    x = applications.mobilenet_v2.preprocess_input(x)
    
    base_model = applications.MobileNetV2(
        input_shape=(96, 96, 3), include_top=False, weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model
    
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(7, activation='softmax')(x)
    
    return Model(inputs, outputs)
```

## ⏱️ Phase 3: Training & Evaluation (Estimated Effort: 6 hours)
**Goal:** Train all models, evaluate them, and generate metrics (F1, confusion matrix, FPS).

### Key Tasks
1. Train architectures using the `class_weight` parameter to offset the Disgust class imbalance.
2. Evaluate best model: compute per-class F1, Weighted F1, and plot a 7x7 Confusion Matrix via Seaborn.
3. Measure CPU inference latency over standard iterations to define the rolling average FPS.

### Checkpoints
- [ ] Training converges correctly and validation loss drops without extreme overfitting.
- [ ] Seaborn heatmap generated correctly (7x7) and exported.
- [ ] Ensure evaluation focuses on Weighted F1 as the primary selection criterion.

## ⏱️ Phase 4: Webcam Deployment (Estimated Effort: 4 hours)
**Goal:** Build the live OpenCV UI with Haar Cascades, stabilization deque, and video recording.

### Key Tasks
1. Initialize `cv2.VideoCapture` and `cv2.VideoWriter` (mp4v codec).
2. Implement Haar Cascade (`haarcascade_frontalface_default.xml`).
3. Implement per-face processing: crop → Gaussian Blur(5,5, sigma=0) → resize → CLAHE → normalize → `predict()`.
4. Implement `collections.deque(maxlen=20)` for temporal prediction smoothing.
5. Draw UI elements (bounding box, emotion label with font scale 0.8, confidence bar, FPS).

### Checkpoints
- [ ] Video feed opens and plays smoothly.
- [ ] Bounding boxes accurately track faces.
- [ ] Text overlays are readable and confidence bars scale correctly (0-100%).
- [ ] Video saves cleanly to `output.mp4`.

### Code Snippet: Prediction Stabilization & UI
```python
import cv2
import numpy as np
from collections import deque, Counter

# Initialize deque for a face
emotion_history = deque(maxlen=20)
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ... inside video loop ...
# Assume crop_img is the processed 48x48 array
preds = model.predict(np.expand_dims(crop_img, axis=0), verbose=0)[0]
max_idx = np.argmax(preds)
confidence = preds[max_idx]

emotion_history.append(max_idx)

# Get most common emotion in last 20 frames
stable_idx = Counter(emotion_history).most_common(1)[0][0]
stable_emotion = EMOTIONS[stable_idx]

# Draw bounding box
cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Draw label (font scale 0.8)
label = f"{stable_emotion} ({confidence*100:.1f}%)"
cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# Draw confidence bar
bar_width = int(w * confidence)
cv2.rectangle(frame, (x, y+h+5), (x + bar_width, y+h+15), (0, 255, 0), -1)
cv2.rectangle(frame, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1) # border
```

## 📂 Recommended File & Module Structure
```text
fer_project/
├── data/
├── src/
│   ├── models/
│   │   ├── __init__.py
│   │   ├── custom_cnn.py
│   │   ├── mobilenet.py
│   │   └── vgg_variant.py
│   ├── data_pipeline.py
│   ├── train.py
│   ├── evaluate.py
│   └── webcam_demo.py
├── haarcascade_frontalface_default.xml
├── README.md
└── requirements.txt
```

## 🛑 Common Pitfalls & Solutions
1. **Low "Disgust" Recall**: 
   - *Pitfall*: The model collapses and ignores the Disgust class entirely due to severe class imbalance.
   - *Solution*: Ensure `class_weight` dictionary is actively balancing the loss. Consider applying focal loss if weights are insufficient.
2. **OpenCV BGR vs TensorFlow RGB**:
   - *Pitfall*: MobileNetV2 expects RGB, but OpenCV reads webcam frames in BGR.
   - *Solution*: Since inputs are initially grayscale, using `tf.image.grayscale_to_rgb` copies the single channel across all 3 channels, avoiding any BGR/RGB mapping mismatches.
3. **Webcam Latency/Stutter**:
   - *Pitfall*: Calling `model.predict()` directly inside the video loop blocks the main UI thread.
   - *Solution*: The `deque` smoothing successfully masks minor stuttering. To maximize FPS, consider offloading prediction to a separate thread via `threading`.
4. **Haar Cascade False Positives**:
   - *Pitfall*: Bounding boxes flicker on background textures.
   - *Solution*: Tune `scaleFactor` (e.g., 1.3) and increase `minNeighbors` (e.g., 5 or 7) in the `cascade.detectMultiScale()` call.
