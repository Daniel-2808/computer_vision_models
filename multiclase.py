import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    roc_curve, precision_recall_curve
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

#DATASET

data = load_iris()
X = data.data
y = data.target

print("Número de muestras:", X.shape[0])
print("Número de variables:", X.shape[1])
print("Número de clases:", len(np.unique(y)))
print("Distribución de clases:\n", pd.Series(y).value_counts())

#DIVISIÓN

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

#ESCALAMIENTO

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


#ONE HOT

y_train_cat = to_categorical(y_train)
y_val_cat = to_categorical(y_val)
y_test_cat = to_categorical(y_test)

#EARLY STOPPING

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

#MODELOS


# Modelo 1
model1 = Sequential([
    Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    Dense(3, activation='softmax')
])

# Modelo 2
model2 = Sequential([
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(3, activation='softmax')
])

# Modelo 3
model3 = Sequential([
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(3, activation='softmax')
])

models = [model1, model2, model3]

for model in models:
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

#ENTRENAMIENTO

histories = []

for i, model in enumerate(models):
    print(f"\nEntrenando Modelo {i+1}")
    history = model.fit(
        X_train, y_train_cat,
        validation_data=(X_val, y_val_cat),
        epochs=100,
        callbacks=[early_stop],
        verbose=0
    )
    histories.append(history)

#GRÁFICAS LOSS & ACC

def plot_history(history, title):
    plt.figure()
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(title + " - Loss")
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title(title + " - Accuracy")
    plt.legend()
    plt.show()

for i, history in enumerate(histories):
    plot_history(history, f"Modelo {i+1}")

#EVALUACIÓN

results = []

for i, model in enumerate(models):
    print(f"\n===== MODELO {i+1} =====")

    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)


    cm = confusion_matrix(y_test, y_pred_classes)
    print("Matriz de confusión:\n", cm)

   
    report = classification_report(y_test, y_pred_classes)
    print("Reporte:\n", report)

    
    roc_auc = roc_auc_score(y_test_cat, y_pred, multi_class='ovr')

   
    pr_auc = average_precision_score(y_test_cat, y_pred)

    
    acc = np.mean(y_pred_classes == y_test)

    results.append((acc, roc_auc, pr_auc))

    print("Accuracy:", acc)
    print("ROC-AUC:", roc_auc)
    print("PR-AUC:", pr_auc)

#MATRIZ DE CONFUSIÓN GRÁFICA

import seaborn as sns

def plot_confusion(cm, title):
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d')
    plt.title(title)
    plt.xlabel("Pred")
    plt.ylabel("Real")
    plt.show()


plot_confusion(cm, "Matriz de Confusión Modelo 3")

#ROC Y PR CURVAS

n_classes = 3

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_cat[:, i], y_pred[:, i])
    plt.plot(fpr, tpr, label=f"Clase {i}")

plt.title("ROC Multiclase")
plt.legend()
plt.show()

for i in range(n_classes):
    precision, recall, _ = precision_recall_curve(y_test_cat[:, i], y_pred[:, i])
    plt.plot(recall, precision, label=f"Clase {i}")

plt.title("Precision-Recall Multiclase")
plt.legend()
plt.show()

#ANÁLISIS DE UMBRAL

confidence = np.max(y_pred, axis=1)

threshold = 0.8
filtered = confidence > threshold

print("\nPredicciones con confianza > 0.8:", np.sum(filtered))
print("Total predicciones:", len(confidence))

#RESULTADOS FINALES

for i, (acc, roc, pr) in enumerate(results):
    print(f"\nModelo {i+1}:")
    print("Accuracy:", acc)
    print("ROC-AUC:", roc)
    print("PR-AUC:", pr)
