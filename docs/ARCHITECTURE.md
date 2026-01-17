# System Architecture

## Overview
The Intelligent Shoplifting Detection System combines three main components:

1. **YOLO Object Detection** - Real-time detection of people and products
2. **DeepSORT Tracking** - Multi-object tracking across frames
3. **LSTM Behavioral Analysis** - Pattern recognition for suspicious activities

## Component Details

### YOLO Detection
- **Model**: YOLOv8n (nano version for speed)
- **Classes**: Focuses on person detection and common retail products
- **Confidence Threshold**: 0.5 (configurable)
- **Purpose**: Initial object detection and localization

### DeepSORT Tracking
- **Features**: Appearance-based tracking with Kalman filtering
- **Max Age**: 50 frames (tracks persist even when temporarily occluded)
- **Initialization**: 3 consecutive detections required
- **Purpose**: Maintain consistent identity across frames

### LSTM Behavioral Analysis
- **Input Features**: 6D feature vector (position, size, aspect ratio, area)
- **Sequence Length**: 30 frames (1 second at 30fps)
- **Classes**: Normal, Suspicious, Shoplifting
- **Architecture**: 2-layer LSTM with 64 hidden units

## Detection Pipeline

1. **Frame Input** → YOLO Detection
2. **Detections** → DeepSORT Tracking
3. **Track Features** → LSTM Analysis
4. **Behavioral Classification** → Alert Generation

## Alert Types

- **Loitering**: Person stays in area > 15 seconds
- **Concealment**: Person-product proximity detection
- **Suspicious Behavior**: LSTM classification
- **Shoplifting**: High-confidence behavioral pattern

## Performance Considerations

- **Real-time**: Optimized for 30fps processing
- **Memory**: Efficient track history management
- **Scalability**: Configurable thresholds and parameters