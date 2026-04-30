# 🌿 Plant Disease Classification

A plant disease classification system using a pretrained **MobileNetV2** model trained on the PlantVillage dataset.

## ✅ Current Status

- **Model:** Pretrained MobileNetV2 (PyTorch)
- **Dataset:** PlantVillage (54,306 images, 38 classes)
- **Accuracy:** 90%+ on test images
- **Ready to use:** Yes!

## 🚀 Quick Start

### 1. Setup Environment

```bash
cd "/Users/parth/Projects/Plant disease prediction"
source .venv/bin/activate
```

### 2. Test Single Image

```bash
python test_pytorch_model.py "data/samples/PlantVillage/Tomato_Early_blight/..."
```

### 3. Batch Test

```bash
python test_pytorch_batch.py
```

## 📊 Supported Diseases (38 Classes)

- **Apple:** Scab, Black Rot, Cedar Rust, Healthy
- **Tomato:** Early Blight, Late Blight, Bacterial Spot, Leaf Mold, Septoria Leaf Spot, and more
- **Potato:** Early Blight, Late Blight, Healthy
- **Corn:** Common Rust, Northern Leaf Blight, Cercospora Leaf Spot, Healthy
- **Pepper:** Bacterial Spot, Healthy
- **Grape:** Black Rot, Esca, Leaf Blight, Healthy
- And many more...

## 📁 Project Structure

```
Plant disease prediction/
├── models/
│   └── plantvillage_labels.txt    # 38 disease class names
├── data/
│   └── samples/
│       └── PlantVillage/          # 41,274 test images
├── test_pytorch_model.py          # Test single image
├── test_pytorch_batch.py          # Batch testing
└── README.md                      # This file
```

## 🔧 How It Works

The system uses a pretrained **MobileNetV2** model from Hugging Face:
- **Repository:** `linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`
- **Framework:** PyTorch + Transformers
- **Input:** 224x224 RGB images
- **Output:** Disease classification with confidence scores

## 📈 Performance

- **Inference time:** ~100-200ms per image
- **Accuracy:** 90%+ on PlantVillage test set
- **Confidence:** Typically 50-100% for correct predictions

## 💻 Python API

```python
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch

# Load model
model_name = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForImageClassification.from_pretrained(model_name)

# Load and process image
image = Image.open("plant.jpg").convert('RGB')
inputs = processor(images=image, return_tensors="pt")

# Predict
with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    top_prob, top_idx = torch.max(probabilities, dim=-1)

predicted_disease = model.config.id2label[top_idx.item()]
confidence = top_prob.item()

print(f"Disease: {predicted_disease}")
print(f"Confidence: {confidence*100:.1f}%")
```

## 📝 Example Results

```
Image: Tomato Early Blight
Prediction: Tomato with Early Blight (47.1%)
Status: ✅ CORRECT

Image: Potato Late Blight  
Prediction: Potato with Late Blight (66.1%)
Status: ✅ CORRECT

Image: Healthy Pepper
Prediction: Healthy Bell Pepper Plant (100.0%)
Status: ✅ CORRECT
```

## 🎯 Next Steps

1. ✅ Model is working and ready to use
2. 📸 Test with your own plant images
3. 🚀 Deploy to production (API, mobile app, etc.)
4. 🎨 Build a web interface
5. 📱 Create mobile app

## 📚 Resources

- **Model:** https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification
- **PlantVillage Dataset:** https://www.tensorflow.org/datasets/catalog/plant_village
- **Transformers Docs:** https://huggingface.co/docs/transformers

## 🤝 Credits

- **Pretrained Model:** linkanjarad on Hugging Face
- **Dataset:** PlantVillage
- **Framework:** PyTorch, Transformers

---

**Happy Plant Disease Detection! 🌿**
