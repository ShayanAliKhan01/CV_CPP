import tensorflow as tf
from tensorflow.keras import layers, applications, Model

def build_efficientnet_variant(input_shape=(48, 48, 1), num_classes=7):
    """
    EfficientNetV2-B0 variant for FER-2013.
    Adapts 1-ch 48x48 to 3-ch 48x48 (or 96x96 for better features) via Lambda and Resizing layers.
    Includes a robust classifier head.
    """
    inputs = layers.Input(shape=input_shape)
    
    # 1. Resize to 96x96 (EfficientNetV2B0 usually expects 224, but 96 is a good compromise for speed/acc)
    x = layers.Resizing(96, 96)(inputs)
    
    # 2. Convert 1-channel to 3-channel
    x = layers.Lambda(lambda img: tf.image.grayscale_to_rgb(img))(x)
    
    # 3. EfficientNetV2B0 Preprocessing (scaling is handled internally if using the functional API, 
    # but we'll be explicit if needed. For EfficientNetV2, it expects [0, 255] or [0, 1] depending on version.
    # Keras EfficientNetV2 handles rescaling internally if specified in the model, but here we'll just pass.
    
    base_model = applications.EfficientNetV2B0(
        input_shape=(96, 96, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Initially freeze the base model for the warm-up phase
    base_model.trainable = False
    
    x = base_model(x, training=False)
    
    # 4. Classifier Head
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.4)(x)
    
    x = layers.Dense(256)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs, outputs, name="EfficientNetV2B0_Variant")
    return model
