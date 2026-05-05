"""
Utility functions for person tracker
"""

import numpy as np
from typing import Dict, Optional


def get_default_intrinsics(width: int = 640, height: int = 360) -> Dict[str, float]:
    """
    Get default camera intrinsics for RealSense at given resolution
    
    Args:
        width: Image width in pixels
        height: Image height in pixels
    
    Returns:
        Dictionary with fx, fy, cx, cy
    """
    return {
        'fx': 325.96 * (width / 640),
        'fy': 325.96 * (height / 360),
        'cx': (width / 2) - 0.45,
        'cy': (height / 2) - 0.01
    }


def filter_targets_by_distance(targets: Dict[int, Dict], max_distance: float = 5.0) -> Dict[int, Dict]:
    """
    Filter targets by maximum distance
    
    Args:
        targets: Output from PersonTracker.update()
        max_distance: Maximum distance in meters
    
    Returns:
        Filtered targets dictionary
    """
    return {tid: t for tid, t in targets.items() if t['z'] <= max_distance}


def get_closest_target(targets: Dict[int, Dict]) -> Optional[Dict]:
    """
    Get the closest target (minimum depth)
    
    Args:
        targets: Output from PersonTracker.update()
    
    Returns:
        Closest target or None if no targets
    """
    if not targets:
        return None
    
    return min(targets.values(), key=lambda t: t['z'])