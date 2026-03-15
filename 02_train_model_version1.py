import numpy as np
import json
import re
import os
DATA_PATH = "data.npz"

data = np.load(DATA_PATH, allow_pickle=True)

train_x = data["train_x"]
valid_x = data["valid_x"]

def extract_class_name(label):
    s = str(label)
    match = re.match(r'^[0-9a-f]{32}(.+)$', s)
    if match:
        return match.group(1)
    return s

train_labels_raw = data["train_y"]
valid_labels_raw = data["valid_y"]

train_class_names = np.array([extract_class_name(l) for l in train_labels_raw])
valid_class_names = np.array([extract_class_name(l) for l in valid_labels_raw])

all_class_names = sorted(set(np.concatenate([train_class_names, valid_class_names])))
num_classes = len(all_class_names)

print(f"Количество классов: {num_classes}")
print(f"Классы: {all_class_names}")

class_to_id = {name: idx for idx, name in enumerate(all_class_names)}
id_to_class = {idx: name for name, idx in class_to_id.items()}

with open("class_mapping.json", "w", encoding="utf-8") as f:
    json.dump({"class_to_id": class_to_id, "id_to_class": {str(k): v for k, v in id_to_class.items()}}, f, ensure_ascii=False, indent=2)

train_y = np.array([class_to_id[name] for name in train_class_names])
valid_y = np.array([class_to_id[name] for name in valid_class_names])

print(f"train_y: min={train_y.min()}, max={train_y.max()}, shape={train_y.shape}")
print(f"valid_y: min={valid_y.min()}, max={valid_y.max()}, shape={valid_y.shape}")

from collections import Counter
train_counts = Counter(train_class_names.tolist())
with open("train_class_counts.json", "w", encoding="utf-8") as f:
    json.dump(dict(sorted(train_counts.items())), f, ensure_ascii=False, indent=2)


DOWNSAMPLE_FACTOR = 5
train_x_ds = train_x[:, ::DOWNSAMPLE_FACTOR, :]
valid_x_ds = valid_x[:, ::DOWNSAMPLE_FACTOR, :]

print(f"Downsampled train_x: {train_x_ds.shape}")
print(f"Downsampled valid_x: {valid_x_ds.shape}")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42)
np.random.seed(42)

input_length = train_x_ds.shape[1]

model = keras.Sequential([
    layers.Input(shape=(input_length, 1)),
    
    layers.Conv1D(32, kernel_size=7, strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=4),
    layers.Dropout(0.2),
    
    layers.Conv1D(64, kernel_size=5, strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=4),
    layers.Dropout(0.2),
    
    layers.Conv1D(128, kernel_size=3, strides=2, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(pool_size=4),
    layers.Dropout(0.3),
    
    layers.Conv1D(256, kernel_size=3, activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling1D(),
    
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy', patience=15, restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
    )
]

EPOCHS = 100
BATCH_SIZE = 32

history = model.fit(
    train_x_ds, train_y,
    validation_data=(valid_x_ds, valid_y),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    verbose=1
)

model.save("model.h5")
print("Модель сохранена: model.h5")

np.savez("training_history.npz",
    loss=history.history['loss'],
    val_loss=history.history['val_loss'],
    accuracy=history.history['accuracy'],
    val_accuracy=history.history['val_accuracy']
)
print("История обучения сохранена: training_history.npz")

val_loss, val_acc = model.evaluate(valid_x_ds, valid_y, verbose=0)
print(f"\nФинальная точность на валидации: {val_acc:.4f}")
print(f"Финальные потери на валидации: {val_loss:.4f}")

print("\n Обучение завершено! Файлы:")
print("  - model.h5")
print("  - training_history.npz")
print("  - class_mapping.json")
print("  - train_class_counts.json")