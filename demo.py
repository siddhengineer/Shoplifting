#!/usr/bin/env python3
"""
Quick demo script for shoplifting detection system
"""

import sys
import os
sys.path.append('src')

from src.models.shoplifting_detector import EnhancedShopliftingDetector
from src.utils.config import Config
from src.utils.logger import setup_logger

def run_demo():
    """Run a quick demo of the shoplifting detection system"""
    
    print("🛡️ Shoplifting Detection System Demo")
    print("=" * 50)
    
    # Setup
    config = Config()
    logger = setup_logger('demo', 'results/')
    
    try:
        # Initialize detector
        print("Initializing detection system...")
        detector = EnhancedShopliftingDetector(config, logger)
        print("✅ System initialized successfully!")
        
        # Check if camera is available
        import cv2
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            cap.release()
            print("📹 Camera detected - ready for live detection")
            
            choice = input("\nStart live detection? (y/n): ").lower()
            if choice == 'y':
                print("\nStarting live detection...")
                print("Press 'q' in the video window to quit")
                detector.run_live_detection(0)
            else:
                print("Demo completed without live detection")
        else:
            print("⚠️ No camera detected - live detection not available")
            print("You can still analyze video files using:")
            print("python src/main.py --mode video --path your_video.mp4")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure all dependencies are installed: pip install -r requirements.txt")
        print("2. Check if YOLO model exists: src/models/yolov8n.pt")
        print("3. Ensure camera permissions are granted")
    
    finally:
        print("\n🏁 Demo finished")

if __name__ == "__main__":
    run_demo()