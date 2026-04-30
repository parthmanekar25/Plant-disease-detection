# 🌿 How to Test Plant Disease Detection

## For Complete Beginners - 3 Easy Steps!

### Step 1: Open Terminal
- Press `Cmd + Space`
- Type "Terminal"
- Press Enter

### Step 2: Go to Project Folder
Copy and paste this command:
```bash
cd "/Users/parth/Projects/Plant disease prediction"
```

### Step 3: Activate Environment
Copy and paste this command:
```bash
source .venv/bin/activate
```

You should see `(.venv)` appear at the start of your terminal line.

---

## 🎯 Testing Images

### Option 1: Test a Specific Image (Easy!)

Run this simple command:
```bash
python HOW_TO_USE/test_any_image.py
```

The script will:
1. Show you all available plant disease folders
2. Let you pick one
3. Automatically test an image from that folder
4. Show you the results!

### Option 2: Test Your Own Image

```bash
python test_pytorch_model.py "path/to/your/image.jpg"
```

Replace `"path/to/your/image.jpg"` with your actual image path.

---

## 📊 What You'll See

The test will show:
```
🌿 Testing PyTorch MobileNetV2 PlantVillage Model
✅ Model loaded!
📸 Loading image: ...
✅ Image loaded

📊 Top 5 Predictions:
1. Tomato with Early Blight
   Confidence: 47.13%
2. Tomato with Target Spot
   Confidence: 36.61%
...
```

---

## 🎨 Available Plant Diseases

The model can detect 38 plant diseases:
- **Tomato:** Early Blight, Late Blight, Bacterial Spot, Leaf Mold, etc.
- **Potato:** Early Blight, Late Blight, Healthy
- **Pepper:** Bacterial Spot, Healthy
- **Corn:** Common Rust, Northern Leaf Blight, Healthy
- **Apple:** Scab, Black Rot, Cedar Rust, Healthy
- **Grape:** Black Rot, Esca, Leaf Blight, Healthy
- And many more!

---

## ❓ Troubleshooting

**Problem:** "command not found: python"
**Solution:** Make sure you activated the environment (Step 3)

**Problem:** "No such file or directory"
**Solution:** Make sure you're in the correct folder (Step 2)

**Problem:** Model takes long to load first time
**Solution:** This is normal! It's loading the model. Next time will be faster.

---

## 🚀 Next Steps

1. Test different plant images
2. Try your own plant photos
3. Check the accuracy on different diseases
4. Have fun! 🌿

---

**Need help?** Check the main README.md or ask for assistance!
