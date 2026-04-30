#!/usr/bin/env python3
"""
Test the downloaded PyTorch MobileNetV2 model directly
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import sys
from pathlib import Path

def test_pytorch_model(image_path):
    """Test image with PyTorch MobileNetV2 model"""
    
    print("="*80)
    print("🌿 Testing PyTorch MobileNetV2 PlantVillage Model")
    print("="*80)
    
    # Load model and processor
    model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    
    print(f"\n📥 Loading model: {model_name}")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    
    print(f"✅ Model loaded!")
    print(f"   Classes: {model.config.num_labels}")
    
    # Load image
    print(f"\n📸 Loading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"✅ Image loaded: {image.size}")
    
    # Preprocess
    inputs = processor(images=image, return_tensors="pt")
    
    # Run inference
    print(f"\n🔮 Running inference...")
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
    
    # Get predictions
    probabilities = torch.nn.functional.softmax(logits, dim=-1)
    top5_prob, top5_indices = torch.topk(probabilities, 5)
    
    # Display results
    print("\n" + "="*80)
    print("📊 Top 5 Predictions:")
    print("="*80)
    
    for i, (idx, prob) in enumerate(zip(top5_indices[0], top5_prob[0]), 1):
        label = model.config.id2label[idx.item()]
        confidence = prob.item()
        print(f"{i}. {label}")
        print(f"   Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
    
    print("="*80)
    
    return top5_indices[0][0].item(), top5_prob[0][0].item()

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_pytorch_model.py <image_path>")
        print("\nExample:")
        print("  python test_pytorch_model.py 'data/samples/PlantVillage/Tomato_Early_blight/...'")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not Path(image_path).exists():
        print(f"❌ Error: Image not found: {image_path}")
        sys.exit(1)
    
    test_pytorch_model(image_path)

if __name__ == "__main__":
    main()
