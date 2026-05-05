"""
Model weights directory - Internal package file
"""
import os

def get_weights_path(filename: str = "yolo11s-pose.engine") -> str:
    """
    Get absolute path to weight file inside package
    This works regardless of where the package is installed
    """
    # Get the absolute path to the weights directory
    weights_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(weights_dir, filename)