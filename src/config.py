import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Data lives directly in the project root: CV_CPP/train/ and CV_CPP/test/
TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')
CHECKPOINTS_DIR = os.path.join(BASE_DIR, 'checkpoints')

# Model and Data Hyperparameters
IMG_SIZE = (48, 48)
BATCH_SIZE = 64
CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
