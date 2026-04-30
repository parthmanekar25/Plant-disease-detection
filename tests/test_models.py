#!/usr/bin/env python3
"""
Test script for YOLOv8 and MobileNetV3 models
Tests both models independently and together
"""

import sys
import cv2
import numpy as np
from pathlib import Path
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.plant_detector import PlantDetector, DiseaseClassifier, DualModelPlantAnalyzer

def test_yolov8():
    """Test YOLOv8 plant detector"""
    print("\n" + "="*60)
    print("🧪 Testing YOLOv8 Plant Detector")
    print("="*60)
    
    try:
        detector = PlantDetector()
        
        # Create a test image
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Run detection
        start = time.time()
        detections = detector.detect(test_image)
        inference_time = time.time() - start
        
        print(f"✅ YOLOv8 loaded successfully!")
        print(f"   Inference time: {inference_time*1000:.2f}ms")
        print(f"   Detections: {len(detections)}")
        
        return True
        
    except Exception as e:
        print(f"❌ YOLOv8 test failed: {e}")
        return False

def test_mobilenetv3():
    """Test MobileNetV3 disease classifier"""
    print("\n" + "="*60)
    print("🧪 Testing MobileNetV3 Disease Classifier")
    print("="*60)
    
    try:
        classifier = DiseaseClassifier()
        
        # Create a test image
        test_image = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        
        # Run classification
        start = time.time()
        predictions = classifier.classify(test_image, top_k=3)
        inference_time = time.time() - start
        
        print(f"✅ MobileNetV3 loaded successfully!")
        print(f"   Inference time: {inference_time*1000:.2f}ms")
        print(f"   Top 3 predictions:")
        for i, (disease, conf) in enumerate(predictions, 1):
            print(f"      {i}. {disease}: {conf:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ MobileNetV3 test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_dual_model():
    """Test complete dual model pipeline"""
    print("\n" + "="*60)
    print("🧪 Testing Dual Model Pipeline")
    print("="*60)
    
    try:
        analyzer = DualModelPlantAnalyzer(conf_threshold=0.3)
        
        # Create a test image with a plant-like blob
        test_image = np.zeros((640, 640, 3), dtype=np.uint8)
        # Draw a green circle (simulating a plant)
        cv2.circle(test_image, (320, 320), 100, (0, 180, 0), -1)
        
        # Run full analysis
        start = time.time()
        analysis = analyzer.analyze_image(test_image, visualize=True)
        inference_time = time.time() - start
        
        print(f"✅ Dual model pipeline working!")
        print(f"   Total inference time: {inference_time*1000:.2f}ms")
        print(f"   Detected plants: {analysis['num_detections']}")
        
        for i, result in enumerate(analysis['results'], 1):
            print(f"\n   Plant {i}:")
            print(f"      Detection confidence: {result['detection_confidence']:.3f}")
            print(f"      Top disease predictions:")
            for disease, conf in result['disease_predictions']:
                print(f"         - {disease}: {conf:.3f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Dual model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_with_sample_images():
    """Test with actual sample images if available"""
    print("\n" + "="*60)
    print("🧪 Testing with Sample Images")
    print("="*60)
    
    samples_dir = Path(__file__).parent.parent / "data" / "samples"
    
    if not samples_dir.exists() or not list(samples_dir.glob("*.jpg")):
        print("⚠️  No sample images found. Run download_models.py first.")
        return False
    
    try:
        analyzer = DualModelPlantAnalyzer(conf_threshold=0.3)
        
        for img_path in samples_dir.glob("*.jpg"):
            print(f"\n📸 Analyzing: {img_path.name}")
            
            image = cv2.imread(str(img_path))
            if image is None:
                print(f"   ❌ Could not load image")
                continue
            
            analysis = analyzer.analyze_image(image, visualize=True)
            
            print(f"   ✅ Processed in {analysis['inference_time']*1000:.2f}ms")
            print(f"   Found {analysis['num_detections']} plant(s)")
            
            # Save annotated result
            output_path = Path(__file__).parent.parent / "results" / f"annotated_{img_path.name}"
            output_path.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(output_path), analysis['annotated_image'])
            print(f"   💾 Saved annotated image: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Sample image test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_performance_benchmark():
    """Benchmark performance metrics"""
    print("\n" + "="*60)
    print("🧪 Performance Benchmark")
    print("="*60)
    
    try:
        analyzer = DualModelPlantAnalyzer(conf_threshold=0.5)
        
        # Test different image sizes
        sizes = [320, 416, 640]
        iterations = 10
        
        print(f"\nRunning {iterations} iterations for each size...\n")
        
        for size in sizes:
            test_image = np.random.randint(0, 255, (size, size, 3), dtype=np.uint8)
            times = []
            
            for _ in range(iterations):
                start = time.time()
                analyzer.analyze_image(test_image, visualize=False)
                times.append(time.time() - start)
            
            avg_time = np.mean(times) * 1000
            fps = 1000 / avg_time
            
            print(f"   Image size {size}x{size}:")
            print(f"      Avg time: {avg_time:.2f}ms")
            print(f"      FPS: {fps:.2f}")
            print(f"      Min/Max: {min(times)*1000:.2f}ms / {max(times)*1000:.2f}ms")
        
        return True
        
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        return False

def main():
    """Run all tests"""
    print("\n" + "🌿 PLANT DETECTION SYSTEM TEST SUITE ".center(60, "="))
    
    results = {
        'YOLOv8': test_yolov8(),
        'MobileNetV3': test_mobilenetv3(),
        'Dual Model': test_dual_model(),
        'Sample Images': test_with_sample_images(),
        'Performance': test_performance_benchmark()
    }
    
    # Summary
    print("\n" + "="*60)
    print("📊 TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {test_name:20s} {status}")
    
    total = len(results)
    passed = sum(results.values())
    
    print(f"\n   Total: {passed}/{total} tests passed")
    print("="*60)
    
    if passed == total:
        print("\n🎉 All tests passed! System ready for use.")
    else:
        print("\n⚠️  Some tests failed. Check output above for details.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
