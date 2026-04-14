import os

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths
DATA_DIR = os.path.join(BASE_DIR, 'data')
if os.path.exists(os.path.join(DATA_DIR, 'chest_xray')):
    DATA_DIR = os.path.join(DATA_DIR, 'chest_xray')

TRAIN_DIR = os.path.join(DATA_DIR, 'train')
TEST_DIR = os.path.join(DATA_DIR, 'test')

MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'pneumonia_model.h5')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')

# Hyperparameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
LEARNING_RATE = 0.001