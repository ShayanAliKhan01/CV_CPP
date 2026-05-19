import os
import argparse
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

from data_pipeline import create_dataset, get_class_weights
from config import TRAIN_DIR, TEST_DIR, CHECKPOINTS_DIR, IMG_SIZE, BATCH_SIZE
from models import build_custom_cnn, build_mobilenet_variant, build_vgg_variant, build_efficientnet_variant

def main(args):
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)
    
    print(f"Loading datasets from {TRAIN_DIR} and {TEST_DIR}...")
    train_ds = create_dataset(TRAIN_DIR, batch_size=args.batch_size, img_size=IMG_SIZE, augment=True)
    val_ds = create_dataset(TEST_DIR, batch_size=args.batch_size, img_size=IMG_SIZE, augment=False, shuffle=False)
    
    print("Computing class weights...")
    class_weight = get_class_weights(TRAIN_DIR)
    
    print(f"Building model: {args.model}")
    if args.model == 'custom_cnn':
        model = build_custom_cnn(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=7)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        
    elif args.model == 'mobilenet':
        model = build_mobilenet_variant(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=7)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        
    elif args.model == 'vgg_variant':
        model = build_vgg_variant(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=7)
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        
    elif args.model == 'efficientnet':
        model = build_efficientnet_variant(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 1), num_classes=7)
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
        loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
        
    else:
        raise ValueError(f"Unknown model architecture: {args.model}")
        
    model.summary()
    
    checkpoint_path = os.path.join(CHECKPOINTS_DIR, f"best_{args.model}.h5")
    
    # --- STAGE 1: WARM-UP ---
    if args.model in ['mobilenet', 'efficientnet']:
        print("\n>>> STAGE 1: Warm-up classifier head...")
        warmup_epochs = 10
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=warmup_epochs,
            class_weight=class_weight,
            verbose=1
        )
        
        print("\n>>> STAGE 2: Fine-tuning entire network...")
        # Unfreeze the base model
        for layer in model.layers:
            if layer.name.lower().startswith('mobilenet') or layer.name.lower().startswith('efficientnet'):
                layer.trainable = True
        
        # Recompile with a much lower learning rate
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5)
        model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
    
    # --- FINAL TRAINING / STAGE 2 ---
    callbacks = [
        ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=12, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7, verbose=1)
    ]
    
    print(f"Starting main training for {args.epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weight,
        callbacks=callbacks
    )
    
    print("Training complete.")
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train FER-2013 Model')
    parser.add_argument('--model', type=str, required=True, choices=['custom_cnn', 'mobilenet', 'vgg_variant', 'efficientnet'], help='Model architecture')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE, help='Batch size')
    args = parser.parse_args()
    main(args)
