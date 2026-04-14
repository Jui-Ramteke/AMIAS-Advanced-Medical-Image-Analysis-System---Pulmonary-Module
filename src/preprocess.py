from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import TRAIN_DIR, TEST_DIR, IMG_SIZE, BATCH_SIZE

def get_data_generators():
    print("Initializing Data Generators...")
    # Data Augmentation prevents the model from memorizing the training images
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        zoom_range=0.2,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR, 
        target_size=IMG_SIZE, 
        batch_size=BATCH_SIZE, 
        class_mode='binary'
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR, 
        target_size=IMG_SIZE, 
        batch_size=BATCH_SIZE, 
        class_mode='binary', 
        shuffle=False
    )

    return train_generator, test_generator