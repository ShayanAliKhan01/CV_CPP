import tensorflow as tf
from tensorflow.keras import layers, applications, Model

def build_mobilenet_variant(input_shape=(48, 48, 1), num_classes=7):
    """
    Pretrained MobileNetV2 (ImageNet, frozen).
    Adapts 1-ch 48x48 to 3-ch 96x96 via Lambda and Resizing layers.
    Trains head only.
    """
    inputs = layers.Input(shape=input_shape)
    
    # Adapt input
    x = layers.Resizing(96, 96)(inputs)
    x = layers.Lambda(lambda img: tf.image.grayscale_to_rgb(img))(x)
    
    # Data is normalized to [0, 1] in pipeline. MobileNetV2 expects [-1, 1].
    x = layers.Lambda(lambda img: (img * 2.0) - 1.0)(x)
    
    base_model = applications.MobileNetV2(
        input_shape=(96, 96, 3), 
        include_top=False, 
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model
    
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return Model(inputs, outputs, name="MobileNetV2_Variant")
