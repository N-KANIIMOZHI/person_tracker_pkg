
## 🔍 Overview

The **Person Tracker Package** is a professional computer vision solution designed for NVIDIA Jetson AGX Orin that combines YOLOv11-pose with 
BotSORT tracking and color-based target locking. It provides real-time 3D position tracking of people with the ability to lock onto individuals wearing specific colors.

### How It Works

1. **Detection**: YOLOv11 detects people and extracts pose keypoints (shoulders, hips)
2. **Tracking**: BotSORT algorithm maintains consistent IDs across frames
3. **Color Analysis**: HSV color detection on torso region to identify target color
4. **Lock Mechanism**: 4/5 match threshold prevents false positives
5. **3D Position**: Depth data converted to real-world X, Y, Z coordinates

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🚀 **Real-time Tracking** | 30+ FPS on Jetson AGX Orin |
| 🎨 **Color Locking** | Track people wearing specific colors (blue, red, green, black, etc.) |
| 📍 **3D Positioning** | Output X, Y, Z coordinates in meters |
| 🔒 **Smart Locking** | 4/5 match threshold, 3-second grace period |
| 🎯 **Torso Detection** | Uses pose keypoints for accurate color checking |
| 🚄 **TensorRT** | Optimized inference for maximum performance |
| 📦 **Plug-and-Play** | Just add your weight file and run |
| 🎥 **RealSense Ready** | Built-in support for Intel RealSense cameras |

### Supported Colors
- 🔴 Red
- 🟢 Green
- 🔵 Blue
- 🟡 Yellow
- 🟣 Violet
- 🟠 Orange
- ⚫ Black
- ⚪ White

---

## 💻 System Requirements

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **Processor** | 4-core ARM CPU | 8-core ARM CPU |
| **RAM** | 8 GB | 16 GB+ |
| **GPU** | NVIDIA GPU with CUDA | Jetson AGX Orin |
| **Camera** | RGB camera | Intel RealSense D435 |
| **Storage** | 2 GB free | 10 GB+ SSD |

### Software Requirements

| Software | Version |
|----------|---------|
| Ubuntu | 20.04 / 22.04 |
| Python | 3.8 - 3.10 |
| JetPack | 5.0+ |
| CUDA | 11.4+ |
| TensorRT | 8.0+ |
| OpenCV | 4.5+ |

### Python Dependencies
```txt
numpy>=1.19.0
opencv-python>=4.5.0
ultralytics>=8.0.0
torch>=2.0.0
pyrealsense2>=2.54.0  # Optional for RealSense camera



📦 Installation Guide
Step 1: Clone the Repository
bash
# Clone from GitHub
git clone https://github.com/N-KANIIMOZHI/person_tracker_pkg.git
cd person_tracker_pkg


Step 2: Create Virtual Environment
bash
# Create virtual environment
python3 -m venv person_tracker_env

# Activate it
source person_tracker_env/bin/activate  # Linux/Mac
# or
person_tracker_env\Scripts\activate     # Windows

# Verify activation
which python  # Should point to virtual environment



Step 3: Install Dependencies
bash
# Upgrade pip
pip install --upgrade pip

# Install required packages
pip install -r requirements.txt

# For RealSense camera support (optional)
pip install pyrealsense2


Step 4: Prepare Model Weight File (if it not exists)
# Create weights directory
mkdir -p person_tracker/weights

# Option A: Copy existing TensorRT engine
cp /path/to/your/yolo11s-pose.engine person_tracker/weights/

# Option B: Export from PyTorch model
python -c "
from ultralytics import YOLO
import shutil
import os

# Export to TensorRT
model = YOLO('yolo11s-pose.pt')
model.export(format='engine', half=True, imgsz=640)

# Move to weights folder
os.makedirs('person_tracker/weights', exist_ok=True)
shutil.move('yolo11s-pose.engine', 'person_tracker/weights/')
print('✓ Model exported successfully!')
"


Step 5: Verify Installation
# Test import
python -c "from person_tracker import PersonTracker; print('✅ Package installed successfully!')"

# Check weight file
ls -la person_tracker/weights/
# Should output: yolo11s-pose.engine

# Run test
python -c "
import numpy as np
from person_tracker import PersonTracker
tracker = PersonTracker(target_color='blue')
print('✅ Tracker initialized!')
"



Quick Start
Run with RealSense Camera (Testing Script)
# Connect your RealSense camera
python testing.py



📖 Usage Guide
'''
from person_tracker import PersonTracker
import pyrealsense2 as rs
import numpy as np

# Setup camera
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 360, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 360, rs.format.z16, 30)
pipeline.start(config)
camera_intrinsics = realsense.get_camera_intrinsics()

# Initialize tracker
tracker = PersonTracker(
    target_color="blue",
    camera_intrinsics=camera_intrinsics
)

# Main loop
try:
    while True:
        frames = pipeline.wait_for_frames()
        rgb = np.asanyarray(frames.get_color_frame().get_data())
        depth = np.asanyarray(frames.get_depth_frame().get_data())
        depth = depth.astype(np.float32) / 1000.0  # Convert mm to meters
        
        targets = tracker.update(rgb, depth)
        
        for tid, target in targets.items():
            print(f"ID {tid}: ({target['x']:.2f}, {target['y']:.2f}, {target['z']:.2f})")
            
except KeyboardInterrupt:
    pipeline.stop()

'''