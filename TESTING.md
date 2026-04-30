# 🧪 Testing Guide - Plant Detection System

Quick guide to test your plant detection system with images and video.

## 📸 Test Images Available

Located in `data/samples/`:
- `tomato_leaf_blight.jpg` - Tomato disease example
- `healthy_apple_leaf.jpg` - Healthy apple leaf
- `potato_early_blight.jpg` - Potato disease
- `corn_common_rust.jpg` - Corn disease
- `grape_black_rot.jpg` - Grape disease
- `strawberry_leaf_scorch.jpg` - Strawberry disease

## 🚀 Quick Start Testing

### 1. Activate Environment
```bash
cd "/Users/parth/Projects/Plant disease prediction"
source .venv/bin/activate
```

### 2. Test Single Image
```bash
python scripts/plant_detector.py \
    --image data/samples/tomato_leaf_blight.jpg \
    --output results/test_result.jpg
```

### 3. Test All Sample Images
```bash
# Create a test script
for img in data/samples/*.jpg; do
    python scripts/plant_detector.py \
        --image "$img" \
        --output "results/$(basename $img)"
    echo "Processed: $img"
done
```

### 4. Real-time Webcam Test
```bash
python scripts/plant_detector.py --video 0
```

Press 'q' to quit.

## 📊 Expected Output

```
🌿 Initializing Dual Model Plant Analyzer...
Loading YOLOv8 model...
Loading MobileNetV3 TFLite model...
✅ Initialization complete!

📊 Analysis Results:
   Detected plants: 1
   Inference time: 0.045s

   Plant 1:
      Tomato___Early_blight: 0.892
      Tomato___Late_blight: 0.067
      Tomato___Bacterial_spot: 0.023

✅ Saved to: results/test_result.jpg
```

## 🔍 Python API Testing

```python
from scripts.plant_detector import DualModelPlantAnalyzer
import cv2
import glob

# Initialize once
analyzer = DualModelPlantAnalyzer(conf_threshold=0.4)

# Test all images
for img_path in glob.glob('data/samples/*.jpg'):
    print(f"\n Testing: {img_path}")
    
    # Load and analyze
    image = cv2.imread(img_path)
    analysis = analyzer.analyze_image(image, visualize=True)
    
    # Print results
    print(f"   Plants found: {analysis['num_detections']}")
    print(f"   Inference: {analysis['inference_time']*1000:.1f}ms")
    
    # Show top prediction for each plant
    for i, result in enumerate(analysis['results']):
        disease, conf = result['disease_predictions'][0]
        print(f"   Plant {i+1}: {disease} ({conf:.2%})")
    
    # Save result
    output = f"results/annotated_{Path(img_path).name}"
    cv2.imwrite(output, analysis['annotated_image'])
```

## 🎯 Performance Testing

Run the benchmark:
```bash
python tests/test_models.py
```

Expected FPS:
- Desktop: **28-30 FPS**
- Raspberry Pi 4: 5-8 FPS
- Raspberry Pi 5: 10-13 FPS
- Raspberry Pi 5 + Coral TPU: **25-30 FPS**

## 🐛 Troubleshooting

**Issue**: Model not found
```bash
python scripts/download_models.py
python scripts/create_mobilenet.py
```

**Issue**: Low FPS
- Reduce image size: `--imgsz 320`
- Lower confidence threshold: `--conf 0.3`

**Issue**: No detections
- Lower confidence: `--conf 0.3`
- Ensure good image quality
- Check if plants are visible

## 📝 Tips for Best Results

1. **Image Quality**: Use clear, well-lit images
2. **Distance**: 0.5-2 meters from plant
3. **Focus**: Ensure leaves are in focus
4. **Lighting**: Natural daylight works best
5. **Angle**: Capture leaves at 45° angle

## 🎬 Next Steps

1. Test with your own images
2. Fine-tune models on your dataset
3. Deploy to Raspberry Pi
4. Integrate with drone
