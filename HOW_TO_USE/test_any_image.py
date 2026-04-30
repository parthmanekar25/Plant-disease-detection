#!/usr/bin/env python3
"""
Simple interactive script for beginners to test plant disease detection
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
from pathlib import Path

def main():
    print("\n" + "="*80)
    print("🌿 PLANT DISEASE DETECTION - EASY TESTER")
    print("="*80)
    
    # Find all disease folders
    plantvillage_dir = Path("data/samples/PlantVillage")
    
    if not plantvillage_dir.exists():
        print("\n❌ Error: PlantVillage dataset not found!")
        print("   Expected location: data/samples/PlantVillage/")
        return
    
    # Get all disease folders
    disease_folders = []
    for folder in sorted(plantvillage_dir.iterdir()):
        if folder.is_dir() and folder.name != "PlantVillage":
            # Check if folder has images
            images = list(folder.glob("*.JPG")) + list(folder.glob("*.jpg"))
            if images:
                disease_folders.append((folder.name, folder, images[0]))
    
    if not disease_folders:
        print("\n❌ No plant disease images found!")
        return
    
    # Show available options
    print(f"\n📁 Found {len(disease_folders)} plant disease categories:")
    print("\n" + "-"*80)
    for i, (name, _, _) in enumerate(disease_folders, 1):
        # Make name more readable
        readable_name = name.replace("___", " - ").replace("_", " ")
        print(f"{i:2d}. {readable_name}")
    print("-"*80)
    
    # Get user choice
    print("\n💡 Enter a number to test that disease (or press Enter for random):")
    choice = input("Your choice: ").strip()
    
    if choice == "":
        # Random choice
        import random
        selected_idx = random.randint(0, len(disease_folders) - 1)
        print(f"\n🎲 Randomly selected: {disease_folders[selected_idx][0]}")
    else:
        try:
            selected_idx = int(choice) - 1
            if selected_idx < 0 or selected_idx >= len(disease_folders):
                print("\n❌ Invalid choice! Using first option.")
                selected_idx = 0
        except ValueError:
            print("\n❌ Invalid input! Using first option.")
            selected_idx = 0
    
    disease_name, disease_folder, test_image = disease_folders[selected_idx]
    
    print("\n" + "="*80)
    print(f"🧪 Testing: {disease_name}")
    print(f"📸 Image: {test_image.name}")
    print("="*80)
    
    # Load model
    print("\n⏳ Loading AI model (this may take a moment)...")
    model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
    
    try:
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForImageClassification.from_pretrained(model_name)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        print("\n💡 Make sure you have internet connection for first-time model download.")
        return
    
    # Load and process image
    print(f"\n📸 Loading image...")
    try:
        image = Image.open(test_image).convert('RGB')
        print(f"✅ Image loaded: {image.size}")
        
        # Display the image
        print(f"🖼️  Opening image in viewer...")
        image.show(title=f"Testing: {disease_name}")
        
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
    
    # Check if correct
    # Normalize both names: remove underscores, "with", extra spaces
    actual_norm = disease_name.lower().replace("___", " ").replace("_", " ")
    predicted_norm = model.config.id2label[top5_indices[0][0].item()].lower()
    
    # Remove common words like "with" for better matching
    actual_words = set(actual_norm.replace("with", "").split())
    predicted_words = set(predicted_norm.replace("with", "").split())
    
    # Check if main disease keywords match (at least 2 words in common)
    common_words = actual_words & predicted_words
    is_correct = len(common_words) >= 2
    
    if is_correct:
        print("✅ CORRECT! The AI correctly identified the disease!")
    else:
        print("⚠️  The AI's top prediction doesn't match the actual disease.")
        print(f"   Actual: {disease_name}")
        print(f"   Predicted: {model.config.id2label[top5_indices[0][0].item()]}")
    
    print("="*80)
    
    # Ask if user wants to test another
    print("\n💡 Want to test another image? Run this script again!")
    print("   Command: python HOW_TO_USE/test_any_image.py")

if __name__ == "__main__":
    main()
