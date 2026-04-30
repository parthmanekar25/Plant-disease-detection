#!/usr/bin/env python3
"""
Plant Detection and Disease Classification System
Combines YOLOv8 for detection and MobileNetV3 for disease classification
"""

import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from ultralytics import YOLO
import time
from typing import List, Dict, Tuple

class PlantDetector:
    """YOLOv8-based plant detector"""
    
    def __init__(self, model_path: str = None, conf_threshold: float = 0.5):
        """
        Initialize plant detector
        
        Args:
            model_path: Path to YOLOv8 model (.pt file)
            conf_threshold: Confidence threshold for detections
        """
        if model_path is None:
            # Use default path
            models_dir = Path(__file__).parent.parent / "models"
            model_path = models_dir / "yolov8n.pt"
        
        print(f"Loading YOLOv8 model from: {model_path}")
        self.model = YOLO(str(model_path))
        self.conf_threshold = conf_threshold
        
    def detect(self, image: np.ndarray, img_size: int = 640) -> List[Dict]:
        """
        Detect plants in image
        
        Args:
            image: Input image (BGR format)
            img_size: Input size for model
            
        Returns:
            List of detections with bbox, confidence, class
        """
        results = self.model(image, imgsz=img_size, conf=self.conf_threshold, verbose=False)
        
        detections = []
        for result in results:
            for box in result.boxes:
                detection = {
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(box.conf.cpu().numpy()),
                    'class_id': int(box.cls.cpu().numpy()),
                    'class_name': self.model.names[int(box.cls.cpu().numpy())]
                }
                detections.append(detection)
        
        return detections

class DiseaseClassifier:
    """MobileNetV3-based disease classifier"""
    
    def __init__(self, model_path: str = None, labels_path: str = None):
        """
        Initialize disease classifier
        
        Args:
            model_path: Path to TFLite model
            labels_path: Path to labels file
        """
        if model_path is None:
            models_dir = Path(__file__).parent.parent / "models"
            model_path = models_dir / "mobilenetv3_plantvillage_base.tflite"
        
        if labels_path is None:
            models_dir = Path(__file__).parent.parent / "models"
            labels_path = models_dir / "plantvillage_labels.txt"
        
        print(f"Loading MobileNetV3 TFLite model from: {model_path}")
        
        # Load TFLite model
        self.interpreter = tf.lite.Interpreter(model_path=str(model_path))
        self.interpreter.allocate_tensors()
        
        # Get input/output details
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        # Load labels
        self.labels = self._load_labels(labels_path)
        
        print(f"Model input shape: {self.input_details[0]['shape']}")
        print(f"Number of classes: {len(self.labels)}")
    
    def _load_labels(self, labels_path: str) -> List[str]:
        """Load class labels from file"""
        with open(labels_path, 'r') as f:
            labels = [line.strip() for line in f.readlines()]
        return labels
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for MobileNetV3"""
        # Get input size from model
        input_shape = self.input_details[0]['shape']
        height, width = input_shape[1], input_shape[2]
        
        # Resize
        img = cv2.resize(image, (width, height))
        
        # Convert BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Normalize to [-1, 1] (MobileNetV3 preprocessing)
        img = img.astype(np.float32)
        img = (img / 127.5) - 1.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def classify(self, image: np.ndarray, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Classify plant disease
        
        Args:
            image: Input image (BGR format)
            top_k: Return top K predictions
            
        Returns:
            List of (class_name, confidence) tuples
        """
        # Preprocess
        input_data = self.preprocess_image(image)
        
        # Run inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Get output
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        predictions = output_data[0]
        
        # Get top K predictions
        top_indices = np.argsort(predictions)[-top_k:][::-1]
        results = [(self.labels[i], float(predictions[i])) for i in top_indices]
        
        return results

class DualModelPlantAnalyzer:
    """Combined detector and classifier for complete plant analysis"""
    
    def __init__(self, 
                 yolo_model_path: str = None,
                 mobilenet_model_path: str = None,
                 labels_path: str = None,
                 conf_threshold: float = 0.5):
        """
        Initialize dual model analyzer
        
        Args:
            yolo_model_path: Path to YOLOv8 model
            mobilenet_model_path: Path to MobileNetV3 TFLite model
            labels_path: Path to PlantVillage labels
            conf_threshold: Confidence threshold for detection
        """
        print("🌿 Initializing Dual Model Plant Analyzer...")
        print("-" * 60)
        
        self.detector = PlantDetector(yolo_model_path, conf_threshold)
        self.classifier = DiseaseClassifier(mobilenet_model_path, labels_path)
        
        print("-" * 60)
        print("✅ Initialization complete!\n")
    
    def analyze_image(self, image: np.ndarray, visualize: bool = True) -> Dict:
        """
        Complete plant analysis: detection + classification
        
        Args:
            image: Input image (BGR format)
            visualize: Whether to create annotated image
            
        Returns:
            Dictionary with detections and classifications
        """
        start_time = time.time()
        
        # Step 1: Detect plants
        detections = self.detector.detect(image)
        
        # Step 2: Classify each detected plant
        results = []
        annotated_image = image.copy() if visualize else None
        
        for i, detection in enumerate(detections):
            # Extract bbox
            x1, y1, x2, y2 = map(int, detection['bbox'])
            
            # Crop detected region
            crop = image[y1:y2, x1:x2]
            
            if crop.size > 0:
                # Classify disease
                classifications = self.classifier.classify(crop, top_k=3)
                
                result = {
                    'detection_id': i,
                    'bbox': detection['bbox'],
                    'detection_confidence': detection['confidence'],
                    'detected_class': detection['class_name'],
                    'disease_predictions': classifications
                }
                results.append(result)
                
                # Visualize
                if visualize:
                    # Draw bbox
                    cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Add labels
                    label = f"{classifications[0][0]}: {classifications[0][1]:.2f}"
                    cv2.putText(annotated_image, label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        inference_time = time.time() - start_time
        
        return {
            'num_detections': len(detections),
            'results': results,
            'inference_time': inference_time,
            'annotated_image': annotated_image
        }
    
    def analyze_video(self, video_source: int = 0, output_path: str = None):
        """
        Real-time video analysis
        
        Args:
            video_source: Camera index or video file path
            output_path: Optional path to save output video
        """
        cap = cv2.VideoCapture(video_source)
        
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print("🎥 Starting video analysis (Press 'q' to quit)...")
        
        fps_history = []
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Analyze frame
                analysis = self.analyze_image(frame, visualize=True)
                
                # Calculate FPS
                fps = 1.0 / analysis['inference_time']
                fps_history.append(fps)
                
                # Display info
                annotated = analysis['annotated_image']
                cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(annotated, f"Plants: {analysis['num_detections']}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                
                # Show
                cv2.imshow('Plant Disease Detection', annotated)
                
                if output_path:
                    out.write(annotated)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            if output_path:
                out.release()
            cv2.destroyAllWindows()
            
            if fps_history:
                print(f"\n📊 Average FPS: {np.mean(fps_history):.2f}")
                print(f"📊 Min/Max FPS: {np.min(fps_history):.2f} / {np.max(fps_history):.2f}")

def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Plant Detection and Disease Classification')
    parser.add_argument('--image', type=str, help='Path to input image')
    parser.add_argument('--video', type=str, help='Path to input video or camera index')
    parser.add_argument('--output', type=str, help='Path to save output')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = DualModelPlantAnalyzer(conf_threshold=args.conf)
    
    if args.image:
        # Analyze image
        image = cv2.imread(args.image)
        if image is None:
            print(f"❌ Error: Could not load image from {args.image}")
            print("   Please check that the file exists and is a valid image.")
            return
        analysis = analyzer.analyze_image(image, visualize=True)
        
        print("\n📊 Analysis Results:")
        print(f"   Detected plants: {analysis['num_detections']}")
        print(f"   Inference time: {analysis['inference_time']:.3f}s")
        
        for i, result in enumerate(analysis['results']):
            print(f"\n   Plant {i+1}:")
            for disease, conf in result['disease_predictions']:
                print(f"      {disease}: {conf:.3f}")
        
        # Show result
        cv2.imshow('Result', analysis['annotated_image'])
        cv2.waitKey(0)
        
        if args.output:
            cv2.imwrite(args.output, analysis['annotated_image'])
            print(f"\n✅ Saved to: {args.output}")
    
    elif args.video:
        # Analyze video
        video_source = int(args.video) if args.video.isdigit() else args.video
        analyzer.analyze_video(video_source, args.output)
    
    else:
        print("Please specify --image or --video")

if __name__ == "__main__":
    main()
