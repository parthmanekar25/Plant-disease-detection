#!/usr/bin/env python3
"""
Upload and test your own plant images
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import sys
from pathlib import Path

def select_image():
    """Get image path from user input"""
    print("\n📁 Enter the path to your plant image:")
    print("   Examples:")
    print("   - /Users/parth/Desktop/plant.jpg")
    print("   - ~/Downloads/leaf.png")
    print("   - Or drag and drop the file here")
    print()
    
    file_path = input("Image path: ").strip()
    
    # Remove quotes if user dragged and dropped
    file_path = file_path.strip("'\"")
    
    # Expand ~ to home directory
    file_path = str(Path(file_path).expanduser())
    
    return file_path

def test_uploaded_image(image_path):
    """Test the uploaded image"""
    
    print("\n" + "="*80)
    print("🌿 PLANT DISEASE DETECTION - UPLOAD YOUR IMAGE")
    print("="*80)
    
    if not image_path:
        print("\n❌ No image selected!")
        return
    
    print(f"\n📸 Selected image: {image_path}")
    
    # Load model
    print("\n⏳ Loading AI model (this may take a moment)...")
    model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        return
    
    # Load and display image
    print(f"\n📸 Loading image...")
    try:
        image = Image.open(image_path).convert('RGB')
        print(f"✅ Image loaded: {image.size}")
        
        # Display the image
        print(f"🖼️  Opening image in viewer...")
        image.show(title="Testing Your Image")
        
    except Exception as e:
        print(f"\n❌ Error loading image: {e}")
        return
    
    # Run prediction
    print(f"\n🔮 Running AI prediction...")
    inputs = processor(images=image, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        top5_prob, top5_indices = torch.topk(probabilities, 5)
    
    # Display results
    print("\n" + "="*80)
    print("📊 RESULTS - Top 5 Predictions:")
    print("="*80)
    
    for i, (idx, prob) in enumerate(zip(top5_indices[0], top5_prob[0]), 1):
        label = model.config.id2label[idx.item()]
        confidence = prob.item()
        
        # Highlight top prediction
        if i == 1:
            print(f"\n🏆 #{i} MOST LIKELY:")
        else:
            print(f"\n#{i}:")
        
        print(f"   Disease: {label}")
        print(f"   Confidence: {confidence*100:.1f}%")
        
        # Show confidence bar
        bar_length = int(confidence * 50)
        bar = "█" * bar_length + "░" * (50 - bar_length)
        print(f"   [{bar}]")
    
    print("\n" + "="*80)
    
    # Show top prediction summary
    top_disease = model.config.id2label[top5_indices[0][0].item()]
    top_confidence = top5_prob[0][0].item()
    
    print(f"\n🎯 DIAGNOSIS:")
    print(f"   Your plant appears to have: {top_disease}")
    print(f"   Confidence: {top_confidence*100:.1f}%")
    
    if top_confidence > 0.7:
        print(f"   ✅ High confidence - likely accurate")
    elif top_confidence > 0.4:
        print(f"   ⚠️  Moderate confidence - check other predictions")
    else:
        print(f"   ⚠️  Low confidence - image may be unclear or disease not in database")
    
    print("="*80)
    
    # Ask if user wants to test another
    print("\n💡 Want to test another image?")
    print("   Run this script again: python HOW_TO_USE/upload_image.py")

def main():
    print("\n" + "="*80)
    print("🌿 PLANT DISEASE DETECTION - UPLOAD YOUR IMAGE")
    print("="*80)
    print("\nThis tool lets you upload ANY plant image from your computer!")
    print("\nSupported formats: JPG, JPEG, PNG")
    print("="*80)
    
    # Select image
    image_path = select_image()
    
    if image_path:
        test_uploaded_image(image_path)
    else:
        print("\n❌ No image selected. Exiting.")

if __name__ == "__main__":
    main()
