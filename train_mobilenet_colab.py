# Plant Disease Classification - MobileNetV3 Training on Google Colab
# Upload this notebook to Google Colab and run with GPU enabled

"""
# 🌿 Plant Disease Classification Training
Train MobileNetV3 on PlantVillage Dataset

## Setup Instructions:
1. Upload this notebook to Google Colab
2. Runtime → Change runtime type → GPU (T4)
3. Upload your PlantVillage dataset or download from Kaggle
4. Run all cells
5. Download trained model at the end

Dataset: PlantVillage (38 plant disease classes)
Model: MobileNetV3-Small
Expected Accuracy: 95%+
Training Time: ~30-45 minutes on T4 GPU
"""

# ============================================================================
# 1. SETUP & INSTALLATIONS
# ============================================================================

!pip install -q tensorflow tensorflow-datasets pillow matplotlib scikit-learn

import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
import zipfile
import shutil

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# 2. DATASET PREPARATION
# ============================================================================

print("\n" + "="*80)
print("📦 DATASET SETUP")
print("="*80)

# Option 1: Upload your own PlantVillage dataset
print("\n📁 Option 1: Upload your PlantVillage.zip file")
print("   Click the folder icon → Upload → Select your PlantVillage.zip")
print("\n📁 Option 2: Download from Kaggle (recommended)")
print("   We'll use TensorFlow Datasets PlantVillage")

# Using TensorFlow Datasets (easiest option)
USE_TFDS = True  # Set to False if you want to upload your own dataset

if USE_TFDS:
    print("\n✅ Using TensorFlow Datasets PlantVillage")
    
    # Load PlantVillage dataset
    (ds_train, ds_val, ds_test), ds_info = tfds.load(
        'plant_village',
        split=['train[:80%]', 'train[80%:90%]', 'train[90%:]'],
        with_info=True,
        as_supervised=True,
    )
    
    NUM_CLASSES = ds_info.features['label'].num_classes
    CLASS_NAMES = ds_info.features['label'].names
    
    print(f"✅ Dataset loaded!")
    print(f"   Classes: {NUM_CLASSES}")
    print(f"   Train samples: {ds_info.splits['train'].num_examples}")
    
else:
    print("\n📤 Please upload your PlantVillage.zip file")
    print("   After upload, update the DATASET_PATH below")
    
    # If you uploaded your own dataset
    DATASET_PATH = "/content/PlantVillage"  # Update this path
    
    # You'll need to implement custom data loading here
    # See the local training script for reference

# ============================================================================
# 3. DATA PREPROCESSING
# ============================================================================

print("\n" + "="*80)
print("🔧 DATA PREPROCESSING")
print("="*80)

IMG_SIZE = 224
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE

def preprocess_image(image, label):
    """Preprocess images for MobileNetV3"""
    # Resize
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    # Normalize to [-1, 1] for MobileNetV3
    image = tf.cast(image, tf.float32)
    image = (image / 127.5) - 1.0
    return image, label

def augment_image(image, label):
    """Data augmentation for training"""
    # Random flip
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    
    # Random brightness
    image = tf.image.random_brightness(image, 0.2)
    
    # Random contrast
    image = tf.image.random_contrast(image, 0.8, 1.2)
    
    # Random rotation (small angles)
    image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    
    return image, label

# Prepare datasets
ds_train = (
    ds_train
    .map(augment_image, num_parallel_calls=AUTOTUNE)
    .map(preprocess_image, num_parallel_calls=AUTOTUNE)
    .cache()
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

ds_val = (
    ds_val
    .map(preprocess_image, num_parallel_calls=AUTOTUNE)
    .cache()
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

ds_test = (
    ds_test
    .map(preprocess_image, num_parallel_calls=AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(AUTOTUNE)
)

print("✅ Data preprocessing complete!")

# Visualize some samples
plt.figure(figsize=(15, 10))
for images, labels in ds_train.take(1):
    for i in range(min(9, len(images))):
        plt.subplot(3, 3, i + 1)
        # Denormalize for display
        img = (images[i].numpy() + 1.0) * 127.5
        img = img.astype(np.uint8)
        plt.imshow(img)
        plt.title(CLASS_NAMES[labels[i]])
        plt.axis('off')
plt.tight_layout()
plt.show()

# ============================================================================
# 4. MODEL CREATION
# ============================================================================

print("\n" + "="*80)
print("🏗️ BUILDING MODEL")
print("="*80)

# Create MobileNetV3 model
base_model = tf.keras.applications.MobileNetV3Small(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Fine-tune the last 20 layers
base_model.trainable = True
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Build complete model
model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

print(f"\n✅ Model created!")
print(f"   Total parameters: {model.count_params():,}")
print(f"   Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# ============================================================================
# 5. TRAINING
# ============================================================================

print("\n" + "="*80)
print("🚀 TRAINING MODEL")
print("="*80)

# Callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        'best_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    ),
    tf.keras.callbacks.TensorBoard(log_dir='./logs')
]

# Train
EPOCHS = 30

history = model.fit(
    ds_train,
    validation_data=ds_val,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

print("\n✅ Training complete!")

# ============================================================================
# 6. EVALUATION
# ============================================================================

print("\n" + "="*80)
print("📊 EVALUATION")
print("="*80)

# Evaluate on test set
test_loss, test_accuracy = model.evaluate(ds_test)
print(f"\n🎯 Test Accuracy: {test_accuracy*100:.2f}%")
print(f"🎯 Test Loss: {test_loss:.4f}")

# Plot training history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Accuracy
ax1.plot(history.history['accuracy'], label='Train Accuracy')
ax1.plot(history.history['val_accuracy'], label='Val Accuracy')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.set_title('Model Accuracy')
ax1.legend()
ax1.grid(True)

# Loss
ax2.plot(history.history['loss'], label='Train Loss')
ax2.plot(history.history['val_loss'], label='Val Loss')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title('Model Loss')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# ============================================================================
# 7. EXPORT TO TFLITE
# ============================================================================

print("\n" + "="*80)
print("📦 EXPORTING TO TFLITE")
print("="*80)

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optimize for size and speed
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Convert
tflite_model = converter.convert()

# Save
tflite_path = 'mobilenetv3_plantvillage_trained.tflite'
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"✅ TFLite model saved: {tflite_path}")
print(f"   Size: {len(tflite_model) / 1024 / 1024:.2f} MB")

# Save labels
labels_path = 'plantvillage_labels.txt'
with open(labels_path, 'w') as f:
    for label in CLASS_NAMES:
        f.write(f"{label}\n")

print(f"✅ Labels saved: {labels_path}")

# ============================================================================
# 8. TEST TFLITE MODEL
# ============================================================================

print("\n" + "="*80)
print("🧪 TESTING TFLITE MODEL")
print("="*80)

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path=tflite_path)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Test on a few samples
correct = 0
total = 0

for images, labels in ds_test.take(10):
    for i in range(len(images)):
        # Prepare input
        input_data = np.expand_dims(images[i].numpy(), axis=0).astype(np.float32)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Get prediction
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predicted_class = np.argmax(output_data[0])
        actual_class = labels[i].numpy()
        
        if predicted_class == actual_class:
            correct += 1
        total += 1

tflite_accuracy = correct / total * 100
print(f"✅ TFLite Model Accuracy: {tflite_accuracy:.2f}% (on {total} samples)")

# ============================================================================
# 9. DOWNLOAD FILES
# ============================================================================

print("\n" + "="*80)
print("📥 DOWNLOAD YOUR TRAINED MODEL")
print("="*80)

print("\n✅ Training complete! Download these files:")
print(f"   1. {tflite_path} - Trained TFLite model")
print(f"   2. {labels_path} - Class labels")
print(f"   3. best_model.h5 - Keras model (optional)")

print("\n📝 To use in your project:")
print("   1. Download the .tflite and .txt files")
print("   2. Replace models/mobilenetv3_plantvillage_base.tflite")
print("   3. Replace models/plantvillage_labels.txt")
print("   4. Run: python test_mobilenet_only.py data/samples/test.png")

# Create download links
from google.colab import files

print("\n⬇️ Click below to download:")
files.download(tflite_path)
files.download(labels_path)

print("\n🎉 All done! Your model is ready to use!")
