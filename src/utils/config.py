"""
Configuration management for shoplifting detection system
"""

import yaml
import os
from typing import Any, Dict

class Config:
    """Configuration manager"""
    
    def __init__(self, config_path: str = 'config.yaml'):
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as f:
                return yaml.safe_load(f)
        else:
            # Return default configuration
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            # Model paths
            'yolo_model_path': 'src/models/yolov8n.pt',
            'lstm_weights_path': 'src/models/lstm_behavior.pth',
            
            # Detection parameters
            'confidence_threshold': 0.5,
            'loitering_threshold': 15,  # seconds
            'concealment_distance': 80,  # pixels
            'sequence_length': 30,  # frames for LSTM
            
            # DeepSORT parameters
            'max_age': 50,
            'n_init': 3,
            'max_cosine_distance': 0.3,
            
            # Alert thresholds
            'behavior_confidence_threshold': 0.7,
            'alert_cooldown': 5,  # seconds between alerts for same track
            
            # Output settings
            'save_alerts': True,
            'save_video': True,
            'log_level': 'INFO'
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value"""
        return self.config.get(key, default)
    
    def set(self, key: str, value: Any):
        """Set configuration value"""
        self.config[key] = value
    
    def save(self):
        """Save configuration to file"""
        with open(self.config_path, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)