import cv2
import numpy as np
import time
import argparse
from collections import deque, Counter
import tensorflow as tf

from config import IMG_SIZE, CLASSES

def main(args):
    print(f"Loading model from {args.model_path}...")
    model = tf.keras.models.load_model(args.model_path)
    
    # Load Haar Cascade
    cascade_path = "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        print(f"Error: Could not load {cascade_path}. Ensure the file exists in the current directory.")
        return
        
    # Initialize VideoCapture
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
        
    # Setup VideoWriter if saving clip
    out = None
    if args.save_clip:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (width, height))
        print("Saving 30-second clip to output.mp4")
        
    start_time = time.time()
    
    # Track emotions per face
    emotion_history = deque(maxlen=20)
    
    # FPS tracking
    fps_history = deque(maxlen=30)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_start_time = time.perf_counter()
        
        # Convert to grayscale for Haar Cascade
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            # Crop face
            face_crop = gray[y:y+h, x:x+w]
            
            # Apply Gaussian Blur (5x5, sigma=0)
            face_crop = cv2.GaussianBlur(face_crop, (5, 5), 0)
            
            # Resize
            face_crop = cv2.resize(face_crop, IMG_SIZE)
            
            # Apply CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            face_crop = clahe.apply(face_crop)
            
            # Normalize to [0, 1] as expected by model
            face_crop = face_crop.astype('float32') / 255.0
            face_crop = np.expand_dims(face_crop, axis=-1)
            face_crop = np.expand_dims(face_crop, axis=0) # Batch dim
            
            # Predict
            preds = model.predict(face_crop, verbose=0)[0]
            max_idx = np.argmax(preds)
            confidence = preds[max_idx]
            
            # Stabilization
            emotion_history.append(max_idx)
            stable_idx = Counter(emotion_history).most_common(1)[0][0]
            stable_emotion = CLASSES[stable_idx].capitalize()
            
            # UI Overlays
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            label = f"{stable_emotion} ({confidence*100:.1f}%)"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Confidence bar
            bar_width = int(w * confidence)
            cv2.rectangle(frame, (x, y+h+5), (x + bar_width, y+h+15), (0, 255, 0), -1)
            cv2.rectangle(frame, (x, y+h+5), (x+w, y+h+15), (255, 255, 255), 1) # Border
            
        frame_end_time = time.perf_counter()
        fps = 1.0 / (frame_end_time - frame_start_time)
        fps_history.append(fps)
        rolling_fps = sum(fps_history) / len(fps_history)
        
        cv2.putText(frame, f"FPS: {rolling_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        # Display
        cv2.imshow('Face Emotion Recognition', frame)
        
        if out:
            out.write(frame)
            if time.time() - start_time > 30: # 30 seconds limit
                break
                
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Webcam Demo for FER')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--save_clip', action='store_true', help='Save a 30s annotated clip')
    args = parser.parse_args()
    main(args)
