"""
Color detection module for torso region
"""

import cv2
import numpy as np
from typing import Tuple, Optional

# HSV Color Ranges
HSV_RANGES = {
    "red":     ([0, 60, 40], [10, 255, 255]),
    "red2":    ([170, 60, 40], [180, 255, 255]),
    "green":   ([36, 50, 70], [89, 255, 255]),
    "blue":    ([90, 50, 70], [135, 255, 255]),
    "yellow":  ([20, 100, 100], [35, 255, 255]),
    "violet":  ([136, 50, 50], [165, 255, 255]),
    "orange":  ([11, 100, 100], [25, 255, 255]),
    "black":   ([0, 0, 0], [180, 255, 50]),
    "white":   ([0, 0, 200], [180, 30, 255])
}

SV_THRESHOLDS = {
    "red":    {"s_min": 80, "v_min": 70},
    "green":  {"s_min": 60, "v_min": 70},
    "blue":   {"s_min": 60, "v_min": 70},
    "yellow": {"s_min": 90, "v_min": 100},
    "violet": {"s_min": 50, "v_min": 70},
    "orange": {"s_min": 100, "v_min": 100},
    "black":  {"s_min": 0, "v_min": 0},
    "white":  {"s_min": 0, "v_min": 200}
}


class ColorDetector:
    """Color detection for torso region"""
    
    @staticmethod
    def detect_color(img: np.ndarray, color: str, thresh: float = 0.20) -> Tuple[bool, Optional[Tuple[int, int, int]]]:
        """
        Detect if image contains target color
        
        Args:
            img: BGR image ROI
            color: Target color name
            thresh: Minimum color ratio threshold
        
        Returns:
            (is_match, (h, s, v)) tuple
        """
        if img.size == 0:
            return False, None
            
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        
        if color == "red":
            l1, u1 = HSV_RANGES["red"]
            l2, u2 = HSV_RANGES["red2"]
            mask = cv2.inRange(hsv, np.array(l1), np.array(u1)) | \
                   cv2.inRange(hsv, np.array(l2), np.array(u2))
        elif color in HSV_RANGES:
            lower, upper = HSV_RANGES[color]
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        else:
            return False, None

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        ratio = cv2.countNonZero(mask) / (img.shape[0] * img.shape[1])
        
        if ratio < thresh:
            return False, None

        hsv_pixels = hsv[mask > 0]
        if len(hsv_pixels) == 0:
            return False, None
            
        h, s, v = map(int, np.mean(hsv_pixels, axis=0))
        
        if color in SV_THRESHOLDS:
            sv = SV_THRESHOLDS[color]
            if s < sv["s_min"] or v < sv["v_min"]:
                return False, None

        return True, (h, s, v)