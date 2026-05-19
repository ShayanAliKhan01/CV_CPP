import tensorflow as tf
import cv2
import numpy as np
import os
from sklearn.utils.class_weight import compute_class_weight

def apply_clahe(image):
    """
    Applies OpenCV CLAHE to a single image tensor.
    image: float32 tensor of shape (48, 48, 1) in range [0, 255]
    Returns float32 tensor of shape (48, 48, 1) in range [0, 255]
    """
    # Convert to uint8 for cv2
    img_uint8 = tf.cast(image, tf.uint8).numpy()
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    res = clahe.apply(img_uint8)
    # Re-expand the channel dimension
    res = np.expand_dims(res, axis=-1)
    return tf.cast(res, tf.float32)

def tf_apply_clahe(image, label):
    """
    TensorFlow wrapper for CLAHE using tf.numpy_function.
    """
    [processed_image] = tf.numpy_function(apply_clahe, [image], [tf.float32])
    # Set shape explicitly as tf.numpy_function loses static shape info
    processed_image.set_shape((48, 48, 1))
    return processed_image, label

def get_class_weights(train_dir):
    """
    Computes class weights to handle imbalanced datasets (like FER-2013 disgust class).
    Returns a dictionary mapping class indices to their computed weight.
    """
    if not os.path.exists(train_dir):
        return None
        
    classes = sorted(os.listdir(train_dir))
    y_train = []
    
    for i, cls in enumerate(classes):
        cls_dir = os.path.join(train_dir, cls)
        if os.path.isdir(cls_dir):
            num_samples = len(os.listdir(cls_dir))
            y_train.extend([i] * num_samples)
            
    if not y_train:
        return None
        
    class_weights = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    return dict(enumerate(class_weights))

def create_dataset(data_dir, batch_size=64, img_size=(48, 48), augment=False, shuffle=True):
    """
    Creates a tf.data.Dataset with optional augmentation and mandatory CLAHE preprocessing.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory {data_dir} does not exist.")
        
    # 1. Load dataset (this inherently batches the dataset)
    ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels='inferred',
        label_mode='categorical',
        color_mode='grayscale',
        batch_size=batch_size,
        image_size=img_size,
        shuffle=shuffle
    )
    
    # 2. Unbatch to apply CLAHE to individual images efficiently
    ds = ds.unbatch()
    ds = ds.map(tf_apply_clahe, num_parallel_calls=tf.data.AUTOTUNE)
    
    # 3. Re-batch
    ds = ds.batch(batch_size)
    
    # 4. Apply augmentations if required
    if augment:
        # Stronger augmentation suite
        augmentation_model = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1), # ~36 degrees
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
            tf.keras.layers.RandomContrast(0.1)
        ])
        
        def apply_augmentations(image, label):
            image = augmentation_model(image, training=True)
            return image, label
            
        ds = ds.map(apply_augmentations, num_parallel_calls=tf.data.AUTOTUNE)
        
    # 5. Normalize pixel values to [0, 1]
    ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    
    return ds.prefetch(tf.data.AUTOTUNE)
