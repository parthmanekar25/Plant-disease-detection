# 🚀 Google Colab Training Guide

## Quick Start (3 Steps)

### 1. Open Google Colab
- Go to: https://colab.research.google.com/
- File → Upload notebook → Select `train_mobilenet_colab.py`
- Or: File → New notebook → Copy/paste the code

### 2. Enable GPU
- Runtime → Change runtime type → Hardware accelerator: **GPU (T4)**
- Click Save

### 3. Run All Cells
- Runtime → Run all
- Training will take ~30-45 minutes
- Final accuracy: 95%+ expected

## What the Script Does

1. ✅ Installs TensorFlow and dependencies
2. ✅ Downloads PlantVillage dataset (54,306 images, 38 classes)
3. ✅ Preprocesses images (resize, normalize, augment)
4. ✅ Trains MobileNetV3 with transfer learning
5. ✅ Evaluates on test set
6. ✅ Exports to TFLite format
7. ✅ Downloads trained model to your computer

## After Training

### Download Files
The script will automatically download:
- `mobilenetv3_plantvillage_trained.tflite` (~2-3 MB)
- `plantvillage_labels.txt` (38 class names)

### Replace Local Models
```bash
# In your project directory
mv mobilenetv3_plantvillage_trained.tflite models/mobilenetv3_plantvillage_base.tflite
mv plantvillage_labels.txt models/plantvillage_labels.txt
```

### Test Your Trained Model
```bash
cd "/Users/parth/Projects/Plant disease prediction"
source .venv/bin/activate

# Test on PlantVillage images
python test_plantvillage_samples.py

# Or test on single image
python test_mobilenet_only.py "data/samples/PlantVillage/Tomato_Early_blight/cb0e04ea-9d44-4c3f-b528-d7aa32aa0b85___RS_Erly.B 7850.JPG"
```

## Expected Results

**Before Training (Current):**
- Accuracy: 0%
- All predictions: Random guessing

**After Training:**
- Accuracy: 95-98%
- Correct disease classification
- High confidence scores (>90%)

## Training Details

- **Dataset:** PlantVillage (54,306 images)
- **Classes:** 38 plant diseases
- **Model:** MobileNetV3-Small
- **Input size:** 224x224
- **Batch size:** 32
- **Epochs:** 30 (with early stopping)
- **Data augmentation:** Flip, brightness, contrast, rotation
- **GPU:** T4 (free on Colab)
- **Training time:** 30-45 minutes

## Troubleshooting

**Issue:** "Runtime disconnected"
- Solution: Colab free tier has time limits. Save checkpoints and resume.

**Issue:** "Out of memory"
- Solution: Reduce BATCH_SIZE from 32 to 16 in the script

**Issue:** "Dataset download fails"
- Solution: The script uses TensorFlow Datasets which should work automatically

## Alternative: Use Your Own Dataset

If you want to use your local PlantVillage folder instead:

1. Zip your `data/samples/PlantVillage` folder
2. Upload to Colab
3. In the script, set `USE_TFDS = False`
4. Update `DATASET_PATH` to your uploaded zip location

## Next Steps

1. ✅ Upload script to Colab
2. ✅ Enable GPU
3. ✅ Run all cells
4. ✅ Wait 30-45 minutes
5. ✅ Download trained model
6. ✅ Replace local model files
7. ✅ Test and enjoy 95%+ accuracy!
