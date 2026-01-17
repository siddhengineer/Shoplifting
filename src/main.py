#!/usr/bin/env python3
"""
Intelligent Shoplifting Detection System
Main entry point for the shoplifting detection application
"""

import argparse
import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))

from models.shoplifting_detector import EnhancedShopliftingDetector
from utils.config import Config
from utils.logger import setup_logger

def main():
    parser = argparse.ArgumentParser(description='Intelligent Shoplifting Detection System')
    parser.add_argument('--mode', choices=['live', 'video'], default='live',
                       help='Detection mode: live camera or video file')
    parser.add_argument('--path', type=str, help='Path to video file (required for video mode)')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--output', type=str, default='results/',
                       help='Output directory for results')
    parser.add_argument('--camera', type=int, default=0,
                       help='Camera index for live mode')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger('shoplifting_detection', args.output)
    
    # Load configuration
    config = Config(args.config)
    
    # Validate arguments
    if args.mode == 'video' and not args.path:
        logger.error("Video path is required for video mode")
        sys.exit(1)
    
    if args.mode == 'video' and not os.path.exists(args.path):
        logger.error(f"Video file not found: {args.path}")
        sys.exit(1)
    
    # Initialize detector
    try:
        detector = EnhancedShopliftingDetector(config, logger)
        logger.info("Shoplifting detector initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        sys.exit(1)
    
    # Run detection
    try:
        if args.mode == 'live':
            logger.info(f"Starting live detection with camera {args.camera}")
            detector.run_live_detection(args.camera)
        else:
            logger.info(f"Starting video analysis: {args.path}")
            detector.run_video_analysis(args.path, args.output)
            
    except KeyboardInterrupt:
        logger.info("Detection stopped by user")
    except Exception as e:
        logger.error(f"Detection failed: {e}")
        sys.exit(1)
    finally:
        detector.cleanup()
        logger.info("Detection system shutdown complete")

if __name__ == "__main__":
    main()