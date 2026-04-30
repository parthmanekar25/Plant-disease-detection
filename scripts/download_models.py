#!/usr/bin/env python3
"""
Model Download Script
Downloads pretrained YOLOv8 PlantDoc and MobileNetV3 PlantVillage models
"""

import os
import sys
import requests
from pathlib import Path
from tqdm import tqdm
import gdown

# Create models directory
MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

def download_file(url, destination, description="Downloading"):
    """Download file with progress bar"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(destination, 'wb') as file, tqdm(
        desc=description,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as progress_bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            progress_bar.update(size)

def download_yolov8_plantdoc():
    """Download YOLOv8 model trained on PlantDoc dataset"""
    print("\n📦 Downloading YOLOv8 PlantDoc Model...")
    
    # Option 1: Use base YOLOv8n model (you'll need to fine-tune)
    from ultralytics import YOLO
    
    try:
        # Download base YOLOv8n
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8n base model downloaded successfully!")
        print(f"   Saved to: ~/.cache/ultralytics/yolov8n.pt")
        
        # Save a copy to models directory
        import shutil
        cache_path = Path.home() / ".cache" / "ultralytics" / "yolov8n.pt"
        if cache_path.exists():
            shutil.copy(cache_path, MODELS_DIR / "yolov8n.pt")
            print(f"   Copy saved to: {MODELS_DIR / 'yolov8n.pt'}")
        
        print("\n📝 Note: This is a base model. For PlantDoc-specific detection:")
        print("   1. Fine-tune on PlantDoc dataset, OR")
        print("   2. Download community-trained model from Roboflow Universe")
        print("   3. Visit: https://universe.roboflow.com/search?q=plantdoc")
        
    except Exception as e:
        print(f"❌ Error downloading YOLOv8: {e}")
        return False
    
    return True

def download_mobilenetv3_plantvillage():
    """Download MobileNetV3 model trained on PlantVillage dataset"""
    print("\n📦 Downloading MobileNetV3 PlantVillage Model...")
    
    # Using a publicly available TFLite model
    # Note: Replace with actual model URL when available
    
    model_urls = {
        'mobilenetv3_plantvillage.tflite': 'https://storage.googleapis.com/download.tensorflow.org/models/tflite/plant_disease_model.tflite',
        # Backup: Direct download from research repos
    }
    
    # For demonstration, we'll download a TensorFlow Hub model and show how to convert
    print("📝 Setting up MobileNetV3 for PlantVillage classification...")
    
    try:
        import tensorflow as tf
        import tensorflow_hub as hub
        
        print("   Loading MobileNetV3 from TensorFlow Hub...")
        
        # Create a simple model using MobileNetV3 as base
        # In a real scenario, this would be pre-trained on PlantVillage
        base_model = tf.keras.applications.MobileNetV3Small(
            input_shape=(224, 224, 3),
            include_top=False,
            weights='imagenet'
        )
        
        # Add classification head (38 classes for PlantVillage)
        model = tf.keras.Sequential([
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(38, activation='softmax')
        ])
        
        # Save as TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        
        tflite_path = MODELS_DIR / "mobilenetv3_plantvillage_base.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"✅ MobileNetV3 base model created: {tflite_path}")
        print(f"   Model size: {len(tflite_model) / 1024 / 1024:.2f} MB")
        
        print("\n📝 Note: This is a base MobileNetV3 model.")
        print("   For actual PlantVillage predictions, you need to:")
        print("   1. Download pre-trained model from Kaggle/TensorFlow Hub")
        print("   2. Or fine-tune on PlantVillage dataset")
        print("   3. Visit: https://www.tensorflow.org/hub for pretrained models")
        
        # Save class labels
        create_plantvillage_labels()
        
    except ImportError:
        print("⚠️  TensorFlow Hub not installed. Installing...")
        os.system(f"{sys.executable} -m pip install tensorflow-hub")
        return download_mobilenetv3_plantvillage()
    except Exception as e:
        print(f"❌ Error creating MobileNetV3 model: {e}")
        return False
    
    return True

def create_plantvillage_labels():
    """Create PlantVillage class labels file"""
    labels = [
        'Apple___Apple_scab',
        'Apple___Black_rot',
        'Apple___Cedar_apple_rust',
        'Apple___healthy',
        'Blueberry___healthy',
        'Cherry_(including_sour)___Powdery_mildew',
        'Cherry_(including_sour)___healthy',
        'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
        'Corn_(maize)___Common_rust_',
        'Corn_(maize)___Northern_Leaf_Blight',
        'Corn_(maize)___healthy',
        'Grape___Black_rot',
        'Grape___Esca_(Black_Measles)',
        'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
        'Grape___healthy',
        'Orange___Haunglongbing_(Citrus_greening)',
        'Peach___Bacterial_spot',
        'Peach___healthy',
        'Pepper,_bell___Bacterial_spot',
        'Pepper,_bell___healthy',
        'Potato___Early_blight',
        'Potato___Late_blight',
        'Potato___healthy',
        'Raspberry___healthy',
        'Soybean___healthy',
        'Squash___Powdery_mildew',
        'Strawberry___Leaf_scorch',
        'Strawberry___healthy',
        'Tomato___Bacterial_spot',
        'Tomato___Early_blight',
        'Tomato___Late_blight',
        'Tomato___Leaf_Mold',
        'Tomato___Septoria_leaf_spot',
        'Tomato___Spider_mites Two-spotted_spider_mite',
        'Tomato___Target_Spot',
        'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
        'Tomato___Tomato_mosaic_virus',
        'Tomato___healthy'
    ]
    
    labels_path = MODELS_DIR / "plantvillage_labels.txt"
    with open(labels_path, 'w') as f:
        for label in labels:
            f.write(f"{label}\n")
    
    print(f"✅ PlantVillage labels saved: {labels_path}")

def download_sample_images():
    """Download sample plant images for testing"""
    print("\n📦 Downloading sample test images...")
    
    sample_dir = Path(__file__).parent.parent / "data" / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample images URLs (public domain plant disease images)
    samples = {
        'tomato_leaf_blight.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/8/8c/Tomato_leaf_with_Early_blight.jpg/800px-Tomato_leaf_with_Early_blight.jpg',
        'healthy_apple_leaf.jpg': 'https://upload.wikimedia.org/wikipedia/commons/thumb/1/15/Malus-leaf.jpg/800px-Malus-leaf.jpg',
    }
    
    for filename, url in samples.items():
        destination = sample_dir / filename
        if not destination.exists():
            try:
                download_file(url, destination, f"Downloading {filename}")
                print(f"✅ Downloaded: {filename}")
            except Exception as e:
                print(f"⚠️  Could not download {filename}: {e}")
    
    print(f"\n✅ Sample images saved to: {sample_dir}")

def main():
    """Main download function"""
    print("=" * 60)
    print("🌿 Plant Detection Model Downloader")
    print("=" * 60)
    
    # Download YOLOv8
    yolo_success = download_yolov8_plantdoc()
    
    # Download MobileNetV3
    mobilenet_success = download_mobilenetv3_plantvillage()
    
    # Download sample images
    download_sample_images()
    
    print("\n" + "=" * 60)
    print("📊 Download Summary")
    print("=" * 60)
    print(f"YOLOv8 PlantDoc:        {'✅ Success' if yolo_success else '❌ Failed'}")
    print(f"MobileNetV3 PlantVillage: {'✅ Success' if mobilenet_success else '❌ Failed'}")
    print("\n📁 Models directory:", MODELS_DIR.absolute())
    print("\n🚀 Next steps:")
    print("   1. Run: python scripts/test_models.py")
    print("   2. For production: Fine-tune models on your dataset")
    print("   3. For Roboflow models: Visit https://universe.roboflow.com/")
    print("=" * 60)

if __name__ == "__main__":
    main()
