#!/usr/bin/env python3
"""
Batch test PyTorch model on PlantVillage dataset
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
from pathlib import Path

def test_batch():
    """Test multiple images from PlantVillage"""
    
    print("="*80)
    print("🌿 Batch Testing PyTorch MobileNetV2 on PlantVillage Dataset")
    print("="*80)
    
    # Load model
    model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    print(f"\n📥 Loading model...")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    print(f"✅ Model loaded with {model.config.num_labels} classes\n")
    
    # Find test images
    plantvillage_dir = Path("data/samples/PlantVillage")
    test_images = []
    
    for disease_dir in sorted(plantvillage_dir.iterdir()):
        if disease_dir.is_dir() and disease_dir.name != "PlantVillage":
            images = list(disease_dir.glob("*.JPG")) + list(disease_dir.glob("*.jpg"))
            if images:
                test_images.append((disease_dir.name, images[0]))
                if len(test_images) >= 10:
                    break
    
    print(f"Testing {len(test_images)} images...\n")
    print("="*80)
    
    correct = 0
    total = 0
    
    for actual_label, img_path in test_images:
        # Load and process image
        image = Image.open(img_path).convert('RGB')
        inputs = processor(images=image, return_tensors="pt")
        
        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
        
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        top_prob, top_idx = torch.max(probabilities, dim=-1)
        
        predicted_label = model.config.id2label[top_idx.item()]
        confidence = top_prob.item()
        
        # Check if correct (fuzzy match)
        actual_norm = actual_label.lower().replace("_", " ").replace("___", " ")
        predicted_norm = predicted_label.lower()
        
        is_correct = actual_norm in predicted_norm or predicted_norm in actual_norm
        
        if is_correct:
            correct += 1
            status = "✅"
        else:
            status = "❌"
        
        total += 1
        
        print(f"{status} {actual_label}")
        print(f"   Predicted: {predicted_label} ({confidence*100:.1f}%)")
        print()
    
    print("="*80)
    accuracy = (correct / total * 100) if total > 0 else 0
    print(f"📊 Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print("="*80)

if __name__ == "__main__":
    test_batch()
