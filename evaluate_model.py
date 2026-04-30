#!/usr/bin/env python3
"""
Evaluate PyTorch model on PlantVillage dataset
Calculates Accuracy, Precision, Recall, F1-Score, and generates Confusion Matrix & ROC curves.
"""

from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tqdm import tqdm
import argparse
import os

def evaluate_model(model_name="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification", dataset_path="data/samples/PlantVillage", max_samples=None, output_dir="results"):
    print("="*80)
    print(f"🌿 Evaluating Model: {model_name}")
    print(f"📁 Dataset: {dataset_path}")
    print("="*80)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print(f"\n📥 Loading model...")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    model.to(device)
    print(f"✅ Model loaded and moved to {device}\n")
    
    # Find test images
    plantvillage_dir = Path(dataset_path)
    if not plantvillage_dir.exists():
        print(f"❌ Dataset directory not found: {dataset_path}")
        return
        
    test_images = []
    
    for disease_dir in sorted(plantvillage_dir.iterdir()):
        if disease_dir.is_dir() and disease_dir.name != "PlantVillage":
            # Just test valid images
            images = list(disease_dir.glob("*.JPG")) + list(disease_dir.glob("*.jpg")) + list(disease_dir.glob("*.png")) + list(disease_dir.glob("*.PNG"))
            for img_path in images:
                test_images.append((disease_dir.name, img_path))
                
    if not test_images:
        print(f"❌ No images found in {dataset_path}")
        return
        
    if max_samples:
        import random
        random.seed(42)
        random.shuffle(test_images)
        test_images = test_images[:max_samples]
        
    print(f"Testing {len(test_images)} images...\n")
    
    y_true_str = []
    y_pred_str = []
    y_pred_probs = []
    all_classes = list(model.config.id2label.values())
    
    # Run evaluation
    for actual_label, img_path in tqdm(test_images, desc="Evaluating"):
        try:
            image = Image.open(img_path).convert('RGB')
            inputs = processor(images=image, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            
            top_prob, top_idx = torch.max(probabilities, dim=-1)
            predicted_label = model.config.id2label[top_idx.item()]
            
            y_true_str.append(actual_label)
            y_pred_str.append(predicted_label)
            y_pred_probs.append(probabilities[0].cpu().numpy())
            
        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            
    # Need to map Folder names to Model classes for strict evaluation
    # Let's write a mapping function
    def normalize_name(name):
        return name.lower().replace("_", " ").replace("___", " ")
        
    true_labels_mapped = []
    pred_labels_mapped = []
    
    for t_idx, true_l in enumerate(y_true_str):
        pred_l = y_pred_str[t_idx]
        actual_norm = normalize_name(true_l)
        
        # find best match in all_classes
        best_match = None
        for c in all_classes:
            if normalize_name(c) in actual_norm or actual_norm in normalize_name(c):
                best_match = c
                break
        
        if not best_match:
            # Try keyword overlap
            actual_words = set(actual_norm.replace("with", "").split())
            best_overlap = 0
            for c in all_classes:
                c_words = set(normalize_name(c).replace("with", "").split())
                overlap = len(actual_words & c_words)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = c
                    
        if not best_match:
            best_match = "Unknown" # fallback
            
        true_labels_mapped.append(best_match)
        pred_labels_mapped.append(pred_l)
        
    # Generate Metrics
    print("\n" + "="*80)
    print("📊 CLASSIFICATION REPORT")
    print("="*80)
    available_classes = sorted(list(set(true_labels_mapped + pred_labels_mapped)))
    if "Unknown" in available_classes: available_classes.remove("Unknown")
    
    report = classification_report(true_labels_mapped, pred_labels_mapped, zero_division=0)
    print(report)
    
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write("Model: " + model_name + "\n")
        f.write("Dataset: " + dataset_path + "\n")
        f.write("Total Images: " + str(len(test_images)) + "\n\n")
        f.write(report)
        
    # Confusion Matrix
    print("Generating Confusion Matrix...")
    cm_labels = sorted(list(set(true_labels_mapped) | set(pred_labels_mapped)))
    cm = confusion_matrix(true_labels_mapped, pred_labels_mapped, labels=cm_labels)
    
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=cm_labels, yticklabels=cm_labels)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300)
    plt.close()
    
    # ROC Curves (One-vs-Rest)
    # y_pred_probs is a lists of arrays (size num_classes)
    # We need true labels mapped to indices
    model_class_to_idx = {v: k for k, v in model.config.id2label.items()}
    true_indices = []
    
    for t_label in true_labels_mapped:
        if t_label in model_class_to_idx:
            true_indices.append(model_class_to_idx[t_label])
        else:
            true_indices.append(-1) # ignore
            
    # Calculate ROC for top 10 most common classes to avoid overlapping mess
    from collections import Counter
    top_classes = [c for c, _ in Counter(true_labels_mapped).most_common(10) if c != "Unknown"]
    
    plt.figure(figsize=(12, 8))
    for c_name in top_classes:
        if c_name not in model_class_to_idx: continue
        c_idx = model_class_to_idx[c_name]
        
        # Binary true/pred
        y_true_bin = [1 if t == c_idx else 0 for t in true_indices]
        y_score = [probs[c_idx] for probs in y_pred_probs]
        
        if sum(y_true_bin) > 0: # Only plot if we have positive samples
            fpr, tpr, _ = roc_curve(y_true_bin, y_score)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{c_name[:20]} (AUC = {roc_auc:.2f})')
            
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (Top 10 Classes)')
    plt.legend(loc="lower right", fontsize='small')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300)
    plt.close()
    
    print(f"✅ Evaluation complete! Results saved to '{output_dir}/'")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate PyTorch Plant Disease Model")
    parser.add_argument("--model", type=str, default="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification", help="Hugging Face model ID")
    parser.add_argument("--dataset", type=str, default="data/samples/PlantVillage", help="Path to PlantVillage dataset")
    parser.add_argument("--max-samples", type=int, default=None, help="Maximum number of samples to evaluate (for testing)")
    parser.add_argument("--output", type=str, default="results", help="Output directory for plots")
    
    args = parser.parse_args()
    evaluate_model(args.model, args.dataset, args.max_samples, args.output)
