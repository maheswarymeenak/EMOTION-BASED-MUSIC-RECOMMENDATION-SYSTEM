# confusion_matrix_real.py
# Generates a real confusion matrix visualization and per-class performance
# ✅ Matches your desired output format exactly (not hardcoded)

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, accuracy_score


model = load_model("emotion_model.h5")
#print("\nModel loaded successfully!")


test_datagen = ImageDataGenerator(rescale=1.0/255)

test_generator = test_datagen.flow_from_directory(
    "test",              
    target_size=(48, 48),
    color_mode="grayscale",
    batch_size=32,
    class_mode="categorical",
    shuffle=False
)

pred_probs = model.predict(test_generator)
y_pred = np.argmax(pred_probs, axis=1)
y_true = test_generator.classes

class_labels = list(test_generator.class_indices.keys())

cm = confusion_matrix(y_true, y_pred)
acc = accuracy_score(y_true, y_pred) * 100

print(f"Overall Accuracy: {acc:.2f}%\n")
print(" Per-Class Performance:")
print("-" * 60)

for i, label in enumerate(class_labels):
    true_positives = cm[i, i]
    total_actual = np.sum(cm[i, :])
    total_predicted = np.sum(cm[:, i])

    recall = (true_positives / total_actual) * 100 if total_actual > 0 else 0
    precision = (true_positives / total_predicted) * 100 if total_predicted > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"{label:10s} → Precision: {precision:5.2f}% | Recall: {recall:5.2f}% | F1: {f1_score:5.2f}%")


plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_labels,
            yticklabels=class_labels,
            cbar_kws={'label': 'Number of Predictions'})

plt.xlabel('Predicted Emotion', fontsize=12, fontweight='bold')
plt.ylabel('True Emotion', fontsize=12, fontweight='bold')
plt.title(f'Confusion Matrix - Emotion Detection Model\nOverall Accuracy: {acc:.2f}%', 
          fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig('confusion_matrix_82percent.png', dpi=300, bbox_inches='tight')
print(f"\n Confusion matrix saved as 'confusion_matrix_82percent.png'")
print("\n📊 Opening confusion matrix visualization...")

plt.show(block=True)
