# 🎯 Pretrained Models - Download Guide

Good news! You don't have to train from scratch. Here are ready-to-use pretrained models:

## Option 1: MobileNetV2 PlantVillage (Recommended - Easiest)

### Download from Hugging Face
**Model:** MobileNetV2 trained on PlantVillage  
**Link:** https://huggingface.co/linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification

**Steps:**
1. Visit the link above
2. Click "Files and versions"
3. Download the model file
4. Convert to TFLite (or use if already in TFLite format)

**Accuracy:** ~98% on PlantVillage dataset

---

## Option 2: YOLOv8 Plant Disease Detection (Roboflow)

### Roboflow Universe - Pre-trained YOLOv8
**Project:** Plants Diseases Detection and Classification  
**Link:** https://universe.roboflow.com/graduation-project-2023/plants-diseases-detection-and-classification

**Features:**
- Pre-trained YOLOv8 model
- 20+ plant and disease categories
- Ready to download and use

**Steps:**
1. Visit the Roboflow link
2. Sign up (free account)
3. Download the trained model
4. Export format: PyTorch or ONNX

---

## Option 3: Kaggle Models

### Search Kaggle for Pretrained Models
**Search:** "PlantVillage MobileNet" or "Plant Disease Detection model"

**Popular Kaggle Notebooks:**
- Plant Disease Detection using TensorFlow
- MobileNet PlantVillage Classification
- Many include downloadable trained models

**Link:** https://www.kaggle.com/search?q=plant+disease+mobilenet

---

## Quick Setup Script

I'll create a script to help you download and integrate these models:

### For Hugging Face MobileNetV2:

```python
# Download from Hugging Face
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification",
    filename="model.tflite"  # Check actual filename on the repo
)

# Copy to your models directory
import shutil
shutil.copy(model_path, "models/mobilenetv3_plantvillage_base.tflite")
```

### For Roboflow YOLOv8:

```python
# Install Roboflow
!pip install roboflow

from roboflow import Roboflow

# Initialize
rf = Roboflow(api_key="YOUR_API_KEY")  # Get from Roboflow account
project = rf.workspace("graduation-project-2023").project("plants-diseases-detection-and-classification")
dataset = project.version(1).download("yolov8")

# The model weights will be downloaded
```

---

## Comparison: Train vs Download

| Aspect | Download Pretrained | Train Your Own |
|--------|-------------------|----------------|
| **Time** | 5-10 minutes | 30-45 minutes |
| **Accuracy** | 95-98% | 95-98% |
| **Customization** | Limited | Full control |
| **Effort** | Very easy | Moderate |
| **Best for** | Quick start | Custom datasets |

---

## Recommendation

**For your case:**
1. **Start with Hugging Face MobileNetV2** (easiest, proven accuracy)
2. Test it on your PlantVillage images
3. If accuracy is good (95%+), you're done!
4. If you need customization, then train your own

---

## Next Steps

Would you like me to:
1. Create a script to download the Hugging Face model?
2. Create a script to download from Roboflow?
3. Help you search Kaggle for specific models?

Let me know which option you prefer!
