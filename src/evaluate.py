import os
import time
import argparse
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from data_pipeline import create_dataset
from config import TEST_DIR, IMG_SIZE, BATCH_SIZE, CLASSES

def main(args):
    print(f"Loading model from {args.model_path}...")
    model = tf.keras.models.load_model(args.model_path)
    
    print(f"Loading test data from {args.data_dir}...")
    test_ds = create_dataset(args.data_dir, batch_size=args.batch_size, img_size=IMG_SIZE, augment=False, shuffle=False)
    
    # Collect true labels
    y_true = []
    y_pred = []
    
    print("Evaluating model...")
    start_time = time.perf_counter()
    num_samples = 0
    
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(preds, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        num_samples += images.shape[0]
        
    end_time = time.perf_counter()
    total_time = end_time - start_time
    fps = num_samples / total_time
    print(f"CPU Inference Speed: {fps:.2f} FPS")
    
    # Generate classification report
    print("\nClassification Report:")
    report = classification_report(y_true, y_pred, target_names=CLASSES)
    print(report)
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    cm_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to {cm_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate FER-2013 Model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model .h5 file')
    parser.add_argument('--data_dir', type=str, default=TEST_DIR, help='Path to evaluation data directory')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='Batch size for evaluation')
    args = parser.parse_args()
    main(args)
