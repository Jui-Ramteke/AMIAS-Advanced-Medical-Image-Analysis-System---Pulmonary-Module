import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from src.config import IMG_SIZE, LEARNING_RATE

def build_model():
    """
    Builds a Transfer Learning model using MobileNetV2.
    Designed for Explainable AI (Grad-CAM) by naming and exposing the final layers.
    """
    # 1. Define Input Layer explicitly (Industry standard for Keras 3)
    inputs = Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="input_layer")

    # 2. Load MobileNetV2 as a base (Feature Extractor)
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=inputs)
    base_model.trainable = False # Freeze weights
    
    # 3. Add custom Classification Head
    x = base_model.output
    x = GlobalAveragePooling2D(name="gap_layer")(x)
    x = Dense(128, activation='relu', name="fc_layer")(x)
    x = Dropout(0.5, name="dropout_layer")(x)
    
    # Final Sigmoid layer for Binary Classification
    outputs = Dense(1, activation='sigmoid', name="prediction_layer")(x)

    # 4. Construct and Compile Model
    model = Model(inputs=inputs, outputs=outputs, name="Pneumonia_Detection_Model")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')]
    )
    return model