"""
Enhanced Shoplifting Detection System
Combines YOLO object detection, DeepSORT tracking, and LSTM behavioral analysis
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional
import json
import os
from datetime import datetime

class LSTMBehaviorAnalyzer(nn.Module):
    """LSTM network for analyzing behavioral patterns"""
    
    def __init__(self, input_size=6, hidden_size=64, num_layers=2, num_classes=3):
        super(LSTMBehaviorAnalyzer, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, num_classes)
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])  # Take the last output
        return self.softmax(out)

class EnhancedShopliftingDetector:
    """Main shoplifting detection system"""
    
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        
        # Initialize models
        self._initialize_yolo()
        self._initialize_deepsort()
        self._initialize_lstm()
        
        # Detection parameters
        self.confidence_threshold = config.get('confidence_threshold', 0.5)
        self.loitering_threshold = config.get('loitering_threshold', 15)  # seconds
        self.concealment_distance = config.get('concealment_distance', 80)  # pixels
        self.sequence_length = config.get('sequence_length', 30)  # frames for LSTM
        
        # Tracking data structures
        self.track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.sequence_length))
        self.track_start_times: Dict[int, float] = {}
        self.track_behaviors: Dict[int, List[float]] = defaultdict(list)
        self.suspicious_tracks: Dict[int, Dict] = {}
        
        # Statistics
        self.total_detections = 0
        self.suspicious_activities = 0
        self.alerts_generated = []
        
        # Classes of interest for shoplifting detection
        self.person_class = 0  # COCO person class
        self.product_classes = [39, 40, 41, 42, 43, 44, 45, 46, 47]  # bottles, bags, etc.
        
    def _initialize_yolo(self):
        """Initialize YOLO model"""
        model_path = self.config.get('yolo_model_path', 'src/models/yolov8n.pt')
        try:
            self.yolo_model = YOLO(model_path)
            self.logger.info(f"YOLO model loaded from {model_path}")
        except Exception as e:
            self.logger.error(f"Failed to load YOLO model: {e}")
            raise
    
    def _initialize_deepsort(self):
        """Initialize DeepSORT tracker"""
        try:
            self.tracker = DeepSort(
                max_age=self.config.get('max_age', 50),
                n_init=self.config.get('n_init', 3),
                max_cosine_distance=self.config.get('max_cosine_distance', 0.3)
            )
            self.logger.info("DeepSORT tracker initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize DeepSORT: {e}")
            raise
    
    def _initialize_lstm(self):
        """Initialize LSTM behavioral analyzer"""
        try:
            self.lstm_model = LSTMBehaviorAnalyzer()
            
            # Try to load pre-trained weights
            lstm_weights_path = self.config.get('lstm_weights_path', 'src/models/lstm_behavior.pth')
            if os.path.exists(lstm_weights_path):
                self.lstm_model.load_state_dict(torch.load(lstm_weights_path, map_location='cpu'))
                self.logger.info(f"LSTM weights loaded from {lstm_weights_path}")
            else:
                self.logger.warning("No pre-trained LSTM weights found, using random initialization")
            
            self.lstm_model.eval()
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.lstm_model.to(self.device)
            
        except Exception as e:
            self.logger.error(f"Failed to initialize LSTM: {e}")
            raise
    
    def extract_features(self, bbox: List[float], frame_shape: Tuple[int, int]) -> List[float]:
        """Extract features from bounding box for LSTM analysis"""
        x1, y1, x2, y2 = bbox
        frame_h, frame_w = frame_shape[:2]
        
        # Normalize coordinates
        center_x = (x1 + x2) / (2 * frame_w)
        center_y = (y1 + y2) / (2 * frame_h)
        width = (x2 - x1) / frame_w
        height = (y2 - y1) / frame_h
        
        # Calculate aspect ratio and area
        aspect_ratio = width / height if height > 0 else 0
        area = width * height
        
        return [center_x, center_y, width, height, aspect_ratio, area]
    
    def analyze_behavior(self, track_id: int) -> Optional[str]:
        """Analyze behavior using LSTM model"""
        if len(self.track_history[track_id]) < self.sequence_length:
            return None
        
        try:
            # Prepare sequence for LSTM
            sequence = list(self.track_history[track_id])
            sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                prediction = self.lstm_model(sequence_tensor)
                probabilities = prediction.cpu().numpy()[0]
            
            # Behavior classes: 0=Normal, 1=Suspicious, 2=Shoplifting
            behavior_labels = ['Normal', 'Suspicious', 'Shoplifting']
            predicted_class = np.argmax(probabilities)
            confidence = probabilities[predicted_class]
            
            if predicted_class > 0 and confidence > 0.7:  # Suspicious or shoplifting
                return f"{behavior_labels[predicted_class]} ({confidence:.2f})"
            
        except Exception as e:
            self.logger.error(f"LSTM analysis failed: {e}")
        
        return None
    
    def detect_loitering(self, track_id: int, current_time: float) -> bool:
        """Detect loitering behavior"""
        if track_id in self.track_start_times:
            duration = current_time - self.track_start_times[track_id]
            return duration > self.loitering_threshold
        return False
    
    def detect_concealment(self, person_bbox: List[float], product_bboxes: List[List[float]]) -> bool:
        """Detect potential concealment of products"""
        person_center = self.get_bbox_center(person_bbox)
        
        for product_bbox in product_bboxes:
            product_center = self.get_bbox_center(product_bbox)
            distance = np.sqrt(
                (person_center[0] - product_center[0])**2 + 
                (person_center[1] - product_center[1])**2
            )
            
            if distance < self.concealment_distance:
                return True
        return False
    
    def get_bbox_center(self, bbox: List[float]) -> Tuple[int, int]:
        """Calculate center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))
    
    def generate_alert(self, track_id: int, alert_type: str, confidence: float, frame_number: int):
        """Generate and log security alert"""
        alert = {
            'timestamp': datetime.now().isoformat(),
            'track_id': track_id,
            'alert_type': alert_type,
            'confidence': confidence,
            'frame_number': frame_number
        }
        
        self.alerts_generated.append(alert)
        self.suspicious_activities += 1
        self.logger.warning(f"ALERT: {alert_type} detected for track {track_id} (confidence: {confidence:.2f})")
    
    def process_frame(self, frame: np.ndarray, frame_number: int = 0) -> np.ndarray:
        """Process a single frame for shoplifting detection"""
        current_time = time.time()
        
        # YOLO detection
        results = self.yolo_model(frame, verbose=False)[0]
        
        # Prepare detections for DeepSORT
        detections = []
        person_detections = []
        product_detections = []
        
        for box in results.boxes.data.tolist():
            x1, y1, x2, y2, confidence, class_id = box
            
            if confidence > self.confidence_threshold:
                bbox = [x1, y1, x2, y2]
                detections.append((bbox, confidence, int(class_id)))
                
                if int(class_id) == self.person_class:
                    person_detections.append(bbox)
                elif int(class_id) in self.product_classes:
                    product_detections.append(bbox)
        
        # Update tracker
        tracks = self.tracker.update_tracks(detections, frame=frame)
        
        # Process each track
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_tlbr().tolist()
            class_id = track.get_det_class()
            
            # Only analyze person tracks
            if class_id != self.person_class:
                continue
            
            # Initialize tracking data
            if track_id not in self.track_start_times:
                self.track_start_times[track_id] = current_time
            
            # Extract features and update history
            features = self.extract_features(bbox, frame.shape)
            self.track_history[track_id].append(features)
            
            # Behavioral analysis
            behavior_result = self.analyze_behavior(track_id)
            loitering = self.detect_loitering(track_id, current_time)
            concealment = self.detect_concealment(bbox, product_detections)
            
            # Determine alert level
            alert_level = 'Normal'
            color = (0, 255, 0)  # Green
            
            if behavior_result and 'Shoplifting' in behavior_result:
                alert_level = 'Shoplifting Detected'
                color = (0, 0, 255)  # Red
                self.generate_alert(track_id, 'Shoplifting Behavior', 0.9, frame_number)
            elif concealment or (behavior_result and 'Suspicious' in behavior_result):
                alert_level = 'Suspicious Activity'
                color = (0, 165, 255)  # Orange
                if concealment:
                    self.generate_alert(track_id, 'Product Concealment', 0.8, frame_number)
            elif loitering:
                alert_level = 'Loitering'
                color = (0, 255, 255)  # Yellow
            
            # Store suspicious track info
            if alert_level != 'Normal':
                self.suspicious_tracks[track_id] = {
                    'type': alert_level,
                    'start_time': self.track_start_times[track_id],
                    'behavior': behavior_result
                }
            
            # Draw bounding box and label
            cv2.rectangle(frame, 
                         (int(bbox[0]), int(bbox[1])), 
                         (int(bbox[2]), int(bbox[3])), 
                         color, 2)
            
            # Create label
            label = f"ID:{track_id} - {alert_level}"
            if behavior_result:
                label += f" ({behavior_result})"
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, 
                         (int(bbox[0]), int(bbox[1] - label_size[1] - 10)),
                         (int(bbox[0] + label_size[0]), int(bbox[1])),
                         color, -1)
            
            # Draw label text
            cv2.putText(frame, label,
                       (int(bbox[0]), int(bbox[1] - 5)),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Draw statistics
        stats_text = [
            f"Detections: {len(tracks)}",
            f"Suspicious: {len(self.suspicious_tracks)}",
            f"Alerts: {len(self.alerts_generated)}"
        ]
        
        for i, text in enumerate(stats_text):
            cv2.putText(frame, text, (10, 30 + i * 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        self.total_detections += len(tracks)
        return frame
    
    def run_live_detection(self, camera_index: int = 0):
        """Run live detection from camera"""
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open camera {camera_index}")
        
        self.logger.info("Starting live detection. Press 'q' to quit.")
        
        frame_number = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame, frame_number)
                
                # Display
                cv2.imshow('Shoplifting Detection System', processed_frame)
                
                # Check for quit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_number += 1
                
        finally:
            cap.release()
            cv2.destroyAllWindows()
    
    def run_video_analysis(self, video_path: str, output_dir: str):
        """Analyze video file and save results"""
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Setup output video writer
        output_path = os.path.join(output_dir, f"analyzed_{os.path.basename(video_path)}")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        self.logger.info(f"Processing video: {video_path}")
        self.logger.info(f"Output will be saved to: {output_path}")
        
        frame_number = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame, frame_number)
                
                # Write to output
                out.write(processed_frame)
                
                # Progress update
                if frame_number % 100 == 0:
                    progress = (frame_number / total_frames) * 100
                    self.logger.info(f"Progress: {progress:.1f}% ({frame_number}/{total_frames})")
                
                frame_number += 1
                
        finally:
            cap.release()
            out.release()
            
            # Save analysis results
            self._save_analysis_results(output_dir, video_path)
    
    def _save_analysis_results(self, output_dir: str, video_path: str):
        """Save analysis results to JSON file"""
        results = {
            'video_path': video_path,
            'analysis_timestamp': datetime.now().isoformat(),
            'total_detections': self.total_detections,
            'suspicious_activities': self.suspicious_activities,
            'alerts': self.alerts_generated,
            'suspicious_tracks': {
                str(k): v for k, v in self.suspicious_tracks.items()
            }
        }
        
        results_path = os.path.join(output_dir, f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Analysis results saved to: {results_path}")
    
    def cleanup(self):
        """Cleanup resources"""
        cv2.destroyAllWindows()
        self.logger.info("Detector cleanup completed")