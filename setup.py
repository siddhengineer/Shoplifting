#!/usr/bin/env python3
"""
Setup script for Shoplifting Detection System
Handles model downloads, training, and system verification
"""

import os
import sys
import subprocess
import urllib.request
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def download_yolo_model():
    """Download YOLO model if not present"""
    model_path = "src/models/yolov8n.pt"
    
    if os.path.exists(model_path):
        print(f"✅ YOLO model already exists: {model_path}")
        return True
    
    print("📥 Downloading YOLOv8 model...")
    try:
        # Create models directory
        os.makedirs("src/models", exist_ok=True)
        
        # Download from Ultralytics
        url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt"
        urllib.request.urlretrieve(url, model_path)
        
        print(f"✅ YOLO model downloaded: {model_path}")
        return True
    except Exception as e:
        print(f"❌ Failed to download YOLO model: {e}")
        print("Please download manually from: https://github.com/ultralytics/ultralytics")
        return False

def train_lstm_model():
    """Train the LSTM behavioral analysis model"""
    print("🧠 Training LSTM behavioral model...")
    try:
        # Import and run training
        sys.path.append('src')
        from src.models.train_lstm import train_lstm_model
        train_lstm_model()
        print("✅ LSTM model training completed")
        return True
    except Exception as e:
        print(f"❌ LSTM training failed: {e}")
        return False

def verify_system():
    """Verify system components"""
    print("🔍 Verifying system components...")
    
    checks = []
    
    # Check YOLO model
    yolo_path = "src/models/yolov8n.pt"
    checks.append(("YOLO Model", os.path.exists(yolo_path)))
    
    # Check LSTM model
    lstm_path = "src/models/lstm_behavior.pth"
    checks.append(("LSTM Model", os.path.exists(lstm_path)))
    
    # Check directories
    required_dirs = ["src", "data", "results", "notebooks", "docs"]
    for dir_name in required_dirs:
        checks.append((f"Directory: {dir_name}", os.path.exists(dir_name)))
    
    # Check Python packages
    try:
        import cv2
        checks.append(("OpenCV", True))
    except ImportError:
        checks.append(("OpenCV", False))
    
    try:
        import torch
        checks.append(("PyTorch", True))
    except ImportError:
        checks.append(("PyTorch", False))
    
    try:
        from ultralytics import YOLO
        checks.append(("Ultralytics", True))
    except ImportError:
        checks.append(("Ultralytics", False))
    
    # Print results
    print("\nSystem Verification Results:")
    print("-" * 40)
    all_good = True
    for component, status in checks:
        status_icon = "✅" if status else "❌"
        print(f"{status_icon} {component}")
        if not status:
            all_good = False
    
    if all_good:
        print("\n🎉 System setup complete! All components verified.")
        print("\nNext steps:")
        print("1. Run demo: python demo.py")
        print("2. Live detection: python src/main.py --mode live")
        print("3. Video analysis: python src/main.py --mode video --path your_video.mp4")
    else:
        print("\n⚠️ Some components are missing. Please check the failed items above.")
    
    return all_good

def main():
    """Main setup function"""
    print("🛡️ Shoplifting Detection System Setup")
    print("=" * 50)
    
    # Create necessary directories
    directories = ["src/models", "src/utils", "data/train", "data/test", "results", "notebooks", "docs"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    # Setup steps
    steps = [
        ("Installing requirements", install_requirements),
        ("Downloading YOLO model", download_yolo_model),
        ("Training LSTM model", train_lstm_model),
        ("Verifying system", verify_system)
    ]
    
    for step_name, step_func in steps:
        print(f"\n{step_name}...")
        if not step_func():
            print(f"❌ Setup failed at: {step_name}")
            sys.exit(1)
    
    print("\n🚀 Setup completed successfully!")

if __name__ == "__main__":
    main()