import os
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from glob import glob
# scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
# tensorflow
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential , load_model
from tensorflow.keras.callbacks import EarlyStopping , ReduceLROnPlateau , ModelCheckpoint
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adamax
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# others
import warnings
warnings.filterwarnings("ignore")

MODEL_PATH = r"C:\Users\User\OneDrive\Desktop\Brain_MRI\mri_2ndPhase.keras"
TEST_FOLDER = r"C:\Users\User\OneDrive\Desktop\Brain_MRI\archive\TumourClassificationImages\Test"

# =============================

Batch_size = 64
Img_size = (224,224)

def test_df(ts_path):
    classes , class_paths = zip(*[
        (label, os.path.join(ts_path,label,image))
        for label in os.listdir(ts_path)
        for image in os.listdir(os.path.join(ts_path,label))
    ])
    return pd.DataFrame({'Class Path': class_paths, 'Class': classes})

ts_df = test_df(TEST_FOLDER)

# ⚠️ SAME AS TRAINING
test_datagen = ImageDataGenerator(rescale=1./255)

test_generator = test_datagen.flow_from_dataframe(
    ts_df,
    x_col='Class Path',
    y_col='Class',
    target_size=Img_size,
    batch_size=Batch_size,
    class_mode='categorical',
    shuffle=False
)

model = load_model(
    MODEL_PATH,
    custom_objects={
        "Precision": tf.keras.metrics.Precision,
        "Recall": tf.keras.metrics.Recall
    }
)

print("\nModel Loaded\n")

score = model.evaluate(test_generator, verbose=1)
print(f"\nTest Accuracy: {score[1]*100:.2f}%")

preds = model.predict(test_generator)
y_pred = np.argmax(preds, axis=1)
y_true = test_generator.classes

print("\nClassification Report\n")
print(classification_report(
    y_true,
    y_pred,
    target_names=list(test_generator.class_indices.keys())
))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,6))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=test_generator.class_indices.keys(),
            yticklabels=test_generator.class_indices.keys())

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()