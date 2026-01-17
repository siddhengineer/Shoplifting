# Usage Guide

## Quick Start

### 1. Setup
```bash
python setup.py
```

### 2. Run Demo
```bash
python demo.py
```

### 3. Live Detection
```bash
python src/main.py --mode live --camera 0
```

### 4. Video Analysis
```bash
python src/main.py --mode video --path data/test/video.mp4
```

## Configuration

Edit `config.yaml` to customize:

```yaml
# Detection sensitivity
confidence_threshold: 0.5
loitering_threshold: 15
concealment_distance: 80

# Behavioral analysis
behavior_confidence_threshold: 0.7
sequence_length: 30
```

## Command Line Options

### Main Script
- `--mode`: `live` or `video`
- `--path`: Video file path (for video mode)
- `--camera`: Camera index (for live mode)
- `--config`: Configuration file path
- `--output`: Output directory

### Examples
```bash
# Live detection with custom camera
python src/main.py --mode live --camera 1

# Video analysis with custom output
python src/main.py --mode video --path video.mp4 --output results/

# Custom configuration
python src/main.py --config custom_config.yaml
```

## Output Files

### Live Detection
- Real-time display with bounding boxes
- Alert logs in `results/`
- Detection statistics

### Video Analysis
- Processed video with annotations
- JSON results file with:
  - Detection statistics
  - Alert timestamps
  - Suspicious track information

## Alert Interpretation

### Color Coding
- **Green**: Normal behavior
- **Yellow**: Loitering detected
- **Orange**: Suspicious activity
- **Red**: Shoplifting behavior detected

### Alert Types
1. **Loitering**: Extended presence in area
2. **Concealment**: Product-person proximity
3. **Suspicious**: LSTM behavioral classification
4. **Shoplifting**: High-confidence theft pattern

## Troubleshooting

### Common Issues
1. **No camera detected**: Check camera permissions and index
2. **Low performance**: Reduce video resolution or adjust thresholds
3. **False positives**: Tune confidence thresholds in config
4. **Missing models**: Run `python setup.py` to download/train models

### Performance Optimization
- Use GPU acceleration if available
- Adjust `confidence_threshold` for speed vs accuracy
- Reduce `sequence_length` for faster LSTM processing