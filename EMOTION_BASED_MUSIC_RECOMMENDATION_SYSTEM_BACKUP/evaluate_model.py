import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)
import seaborn as sns
import matplotlib.pyplot as plt

# -------------------------------------------------------------
# Paths 
# -------------------------------------------------------------
base_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
train_dir = os.path.join(base_dir, 'train')
test_dir = os.path.join(base_dir, 'test')

print(" Training data path:", train_dir)
print(" Testing data path:", test_dir)

# -------------------------------------------------------------
#  Function to rebuild CNN (same as camera.py)
# -------------------------------------------------------------
def build_model():
    model = Sequential()
    model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(48,48,1)))
    model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.25))
    model.add(Flatten())
    model.add(Dense(1024, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(7, activation='softmax'))
    return model

# -------------------------------------------------------------
#  Try loading model (detect if full model or weights only)
# -------------------------------------------------------------
model = None
try:
    model = load_model('model.h5')
    print(" Loaded full model (architecture + weights).")
except Exception as e:
    print(" model.h5 contains weights only — rebuilding CNN...")
    model = build_model()
    model.load_weights('model.h5')
    print(" Model loaded successfully (weights only)!")

# -------------------------------------------------------------
#  Prepare test data
# -------------------------------------------------------------
val_datagen = ImageDataGenerator(rescale=1./255)
val_generator = val_datagen.flow_from_directory(
    test_dir,
    target_size=(48, 48),
    color_mode="grayscale",
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# -------------------------------------------------------------
#  Make Predictions
# -------------------------------------------------------------
predictions = model.predict(val_generator, verbose=1)
y_pred = np.argmax(predictions, axis=1)
y_true = val_generator.classes
class_labels = list(val_generator.class_indices.keys())

# -------------------------------------------------------------
#  Metrics
# -------------------------------------------------------------
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)

# Optional ROC–AUC (multi-class)
try:
    roc_score = roc_auc_score(y_true, predictions, multi_class='ovr')
except Exception:
    roc_score = None

# -------------------------------------------------------------
# Display Overall Metrics
# -------------------------------------------------------------
print("\n Model Performance Metrics:")
print(f" Accuracy : {accuracy * 100:.2f}%")
print(f" Precision: {precision * 100:.2f}%")
print(f" Recall   : {recall * 100:.2f}%")   
print(f" F1-Score : {f1 * 100:.2f}%")
if roc_score is not None:
    print(f" ROC–AUC  : {roc_score:.3f}")

# -------------------------------------------------------------
#  Per-Class Metrics
# -------------------------------------------------------------
report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)
print("\n Per-Class Metrics:")
for emotion, metrics in report.items():
    if emotion in class_labels:
        print(f"{emotion:10s} → Precision: {metrics['precision']*100:5.2f}% | "
              f"Recall: {metrics['recall']*100:5.2f}% | F1-Score: {metrics['f1-score']*100:5.2f}%")

# -------------------------------------------------------------
# 🔢 Confusion Matrix
# -------------------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels)
plt.xlabel('Predicted Emotion')
plt.ylabel('True Emotion')
plt.title('Confusion Matrix - Emotion Detection Model')
plt.tight_layout()
plt.show()