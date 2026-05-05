"""
Main person tracker module
Input: RGB frame + Depth map
Output: Dict of tracked targets with ID, X, Y, Z
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
from typing import Dict, List, Tuple, Optional
import time
import os

from .color_detector import ColorDetector


class PersonTracker:
    """
    Person Tracker using YOLOv11-pose with TensorRT
    Just works - no configuration needed!
    """
    
    TORSO_KEYPOINTS = [5, 6, 11, 12]
    
    def __init__(self, 
                 target_color: str = "blue",
                 engine_path: Optional[str] = None,
                 grace_period: float = 4.0,
                 color_match_threshold: int = 4,
                 lock_grace_period: float = 3.0,
                 camera_intrinsics: Optional[Dict] = None):
        
        # AUTO-DETECT the weight file path - THIS IS THE MAGIC
        if engine_path is None:
            # Get the absolute path to the weights file inside the package
            package_dir = os.path.dirname(os.path.abspath(__file__))
            engine_path = os.path.join(package_dir, "weights", "yolo11s-pose.engine")
            
            # Also try alternative naming if user has different version
            if not os.path.exists(engine_path):
                # Try other common names
                alt_names = ["yolo11n-pose.engine", "yolov8n-pose.engine", "yolo11s.engine"]
                for alt_name in alt_names:
                    alt_path = os.path.join(package_dir, "weights", alt_name)
                    if os.path.exists(alt_path):
                        engine_path = alt_path
                        break
        
        # Check if file exists with clear error
        if not os.path.exists(engine_path):
            weights_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")
            raise FileNotFoundError(
                f"\n{'='*60}\n"
                f"❌ TensorRT engine not found!\n"
                f"{'='*60}\n"
                f"Expected location: {weights_dir}/yolo11s-pose.engine\n\n"
                f"Please place your YOLO TensorRT engine file in:\n"
                f"  {weights_dir}/\n\n"
                f"Then rename it to: yolo11s-pose.engine\n"
                f"{'='*60}\n"
            )
        
        print(f"[PersonTracker] Loading: {os.path.basename(engine_path)}")
        self.model = YOLO(engine_path)
        self.tracker = "botsort.yaml"
        
        # Tracking state
        self.color_matches = defaultdict(int)
        self.locked_targets = {}
        self.last_seen = {}
        self.target_info = {}
        
        # Configuration
        self.target_color = target_color
        self.grace_period = grace_period
        self.color_match_threshold = color_match_threshold
        self.lock_grace_period = lock_grace_period
        
        # Camera intrinsics (default for 640x360)
        if camera_intrinsics:
            self.fx = camera_intrinsics.get('fx', 325.96)
            self.fy = camera_intrinsics.get('fy', 325.96)
            self.cx = camera_intrinsics.get('cx', 319.55)
            self.cy = camera_intrinsics.get('cy', 179.99)
        else:
            # Default RealSense D435 intrinsics for 640x360
            self.fx = 325.96
            self.fy = 325.96
            self.cx = 319.55
            self.cy = 179.99
        
        # Color detector
        self.color_detector = ColorDetector()
        
        # Performance tracking
        self.fps = 0
        self.frame_count = 0
        self.last_time = time.time()
        
        print(f"[PersonTracker] Ready - Tracking {target_color.upper()}\n")
    
    def _extract_torso_bbox(self, keypoints, frame_shape):
        """Extract bounding box around torso keypoints"""
        if keypoints is None:
            return None
        
        torso_points = []
        try:
            if hasattr(keypoints, 'cpu'):
                keypoints = keypoints.cpu().numpy()
            
            if len(keypoints.shape) == 3:
                keypoints = keypoints[0]
            
            for kp_idx in self.TORSO_KEYPOINTS:
                if kp_idx < len(keypoints) and len(keypoints[kp_idx]) >= 3:
                    x, y, conf = keypoints[kp_idx][0], keypoints[kp_idx][1], keypoints[kp_idx][2]
                    if conf > 0.5:
                        px = int(x * frame_shape[1]) if x < 1 else int(x)
                        py = int(y * frame_shape[0]) if y < 1 else int(y)
                        torso_points.append([px, py])
        except:
            return None
        
        if len(torso_points) < 2:
            return None
        
        torso_points = np.array(torso_points)
        x1 = max(0, np.min(torso_points[:, 0]) - 20)
        y1 = max(0, np.min(torso_points[:, 1]) - 20)
        x2 = min(frame_shape[1], np.max(torso_points[:, 0]) + 20)
        y2 = min(frame_shape[0], np.max(torso_points[:, 1]) + 20)
        
        return [int(x1), int(y1), int(x2), int(y2)] if x2 > x1 and y2 > y1 else None
    
    def _get_min_depth(self, depth_map, bbox):
        """Get minimum valid depth within bounding box"""
        if depth_map is None or bbox is None:
            return float('inf')
        
        x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
        x2 = min(depth_map.shape[1], x2)
        y2 = min(depth_map.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return float('inf')
        
        roi = depth_map[y1:y2, x1:x2]
        valid = roi[(roi > 0) & (roi < 30)]
        
        return float(np.min(valid)) if len(valid) > 0 else float('inf')
    
    def _depth_to_3d(self, depth, x_pixel, y_pixel):
        """Convert depth pixel to 3D coordinates"""
        if depth <= 0 or depth == float('inf'):
            return 0.0, 0.0, 0.0
        z = depth
        x = (x_pixel - self.cx) * z / self.fx
        y = (y_pixel - self.cy) * z / self.fy
        return x, y, z
    
    def _check_torso_color(self, frame, torso_bbox):
        """Check if torso region matches target color"""
        if torso_bbox is None:
            return False
        
        x1, y1, x2, y2 = torso_bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return False
        
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        
        is_match, _ = self.color_detector.detect_color(roi, self.target_color)
        return is_match
    
    def update(self, frame: np.ndarray, depth_map: np.ndarray) -> Dict[int, Dict]:
        """Process frame and return tracked targets"""
        current_time = time.time()
        self.frame_count += 1
        
        if self.frame_count % 30 == 0:
            elapsed = current_time - self.last_time
            self.fps = 30 / elapsed if elapsed > 0 else 0
            self.last_time = current_time
        
        try:
            results = self.model.track(
                frame,
                persist=True,
                tracker=self.tracker,
                verbose=False,
                conf=0.5,
                iou=0.5,
                classes=[0]
            )
        except Exception as e:
            return {}
        
        output = {}
        
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            
            keypoints_list = []
            if results[0].keypoints is not None and results[0].keypoints.data is not None:
                kp_data = results[0].keypoints.data
                if hasattr(kp_data, 'cpu'):
                    kp_data = kp_data.cpu().numpy()
                for i in range(len(kp_data)):
                    keypoints_list.append(kp_data[i])
            
            for i, track_id in enumerate(track_ids):
                bbox = boxes[i].astype(int).tolist()
                
                torso_bbox = None
                if i < len(keypoints_list):
                    torso_bbox = self._extract_torso_bbox(keypoints_list[i], frame.shape)
                
                if torso_bbox is None:
                    torso_bbox = bbox
                
                is_color_match = self._check_torso_color(frame, torso_bbox)
                
                if is_color_match:
                    self.color_matches[track_id] = min(5, self.color_matches[track_id] + 1)
                else:
                    self.color_matches[track_id] = max(0, self.color_matches[track_id] - 1)
                
                is_locked = track_id in self.locked_targets
                
                if not is_locked:
                    if self.color_matches[track_id] >= self.color_match_threshold:
                        self.locked_targets[track_id] = current_time
                        is_locked = True
                        print(f"[LOCK] Target {track_id}")
                else:
                    lock_duration = current_time - self.locked_targets[track_id]
                    if lock_duration > self.lock_grace_period and not is_color_match:
                        del self.locked_targets[track_id]
                        is_locked = False
                        print(f"[UNLOCK] Target {track_id}")
                
                self.last_seen[track_id] = current_time
                
                depth_min = self._get_min_depth(depth_map, bbox)
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                x, y, z = self._depth_to_3d(depth_min, center_x, center_y)
                
                output[track_id] = {
                    'id': track_id,
                    'x': x,
                    'y': y,
                    'z': z,
                    'bbox': bbox,
                    'is_locked': is_locked,
                    'color_match_count': self.color_matches[track_id]
                }
                
                self.target_info[track_id] = output[track_id]
        
        # Cleanup old tracks
        current_ids = set(output.keys())
        for track_id in list(self.color_matches.keys()):
            if track_id not in current_ids:
                last_seen = self.last_seen.get(track_id, 0)
                if current_time - last_seen > self.grace_period:
                    del self.color_matches[track_id]
                    if track_id in self.locked_targets:
                        del self.locked_targets[track_id]
                    if track_id in self.target_info:
                        del self.target_info[track_id]
                    if track_id in self.last_seen:
                        del self.last_seen[track_id]
        
        return output
    
    def get_locked_target(self) -> Optional[Dict]:
        """Get currently locked target"""
        for track_id, info in self.target_info.items():
            if info.get('is_locked', False):
                return info
        return None
    
    def get_all_targets(self) -> Dict[int, Dict]:
        """Get all tracked targets"""
        return self.target_info
    
    def get_fps(self) -> float:
        """Get current processing FPS"""
        return self.fps