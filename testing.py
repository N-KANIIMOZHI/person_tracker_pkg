#!/usr/bin/env python3
"""
RealSense Camera Reader for Person Tracker Package
Reads RGB and Depth frames, sends numpy arrays to PersonTracker
"""

import pyrealsense2 as rs
import numpy as np
import cv2
from person_tracker import PersonTracker
import time

class RealSenseReader:
    """RealSense camera reader for person tracking"""
    
    def __init__(self, 
                 width: int = 640, 
                 height: int = 360, 
                 fps: int = 30):
        """
        Initialize RealSense camera
        
        Args:
            width: RGB/Depth width in pixels
            height: RGB/Depth height in pixels
            fps: Frames per second
        """
        self.width = width
        self.height = height
        self.fps = fps
        
        # Configure RealSense pipeline
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        
        # Enable RGB and Depth streams
        self.config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        self.config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        
        # Start pipeline
        print(f"📷 Initializing RealSense camera: {width}x{height} @ {fps}FPS")
        self.pipeline.start(self.config)
        
        # Wait for camera to warm up
        for _ in range(30):
            self.pipeline.wait_for_frames()
        print("✓ Camera ready\n")
        
        # Get camera intrinsics for 3D projection
        profile = self.pipeline.get_active_profile()
        color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
        self.intrinsics = color_profile.get_intrinsics()
        
        print(f"📊 Camera Intrinsics:")
        print(f"   FX: {self.intrinsics.fx:.2f}")
        print(f"   FY: {self.intrinsics.fy:.2f}")
        print(f"   CX: {self.intrinsics.ppx:.2f}")
        print(f"   CY: {self.intrinsics.ppy:.2f}\n")
    
    def get_aligned_frames(self):
        """
        Get RGB and Depth frames aligned (pixel-perfect correspondence)
        
        Returns:
            rgb_frame: Aligned BGR image
            depth_map: Aligned depth map in meters
            success: Boolean
        """
        try:
            # Create align object
            align = rs.align(rs.stream.color)
            
            # Get frames and align
            frames = self.pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            
            # Get aligned RGB frame
            color_frame = aligned_frames.get_color_frame()
            if not color_frame:
                return None, None, False
            rgb_frame = np.asanyarray(color_frame.get_data())
            
            # Get aligned depth frame
            depth_frame = aligned_frames.get_depth_frame()
            if not depth_frame:
                return None, None, False
            depth_map = np.asanyarray(depth_frame.get_data())
            depth_map = depth_map.astype(np.float32) / 1000.0
            
            return rgb_frame, depth_map, True
            
        except Exception as e:
            print(f"Error getting frames: {e}")
            return None, None, False
    
    def get_camera_intrinsics(self):
        """Get camera intrinsics for 3D projection"""
        return {
            'fx': self.intrinsics.fx,
            'fy': self.intrinsics.fy,
            'cx': self.intrinsics.ppx,
            'cy': self.intrinsics.ppy
        }
    
    def stop(self):
        """Stop RealSense pipeline"""
        self.pipeline.stop()
        print("\n✓ RealSense pipeline stopped")


def main():
    """Main function for person tracking with RealSense"""
    
    # Initialize RealSense reader
    realsense = RealSenseReader(
        width=640,
        height=360,
        fps=30
    )
    
    # Get camera intrinsics
    camera_intrinsics = realsense.get_camera_intrinsics()
    print("Given:", camera_intrinsics)
    
    # Initialize person tracker
    print(" Initializing Person Tracker...")
    tracker = PersonTracker(
        target_color="black",
        # engine_path='yolo11s-pose.engine',  # Your TensorRT engine path
        grace_period=4.0,
        color_match_threshold=4,  # 4/5 matches to lock
        lock_grace_period=3.0,
        camera_intrinsics=camera_intrinsics
    )
    
    # Create display window
    cv2.namedWindow('Person Tracking', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Person Tracking', 1280, 720)
    
    # Performance monitoring
    fps_display = 0
    frame_count = 0
    last_time = time.time()
    
    print("\n" + "="*60)
    print("🎯 Real-time Person Tracking Started")
    print("   Target Color: BLUE")
    print("   Press 'q' to quit")
    print("   Press 's' to save snapshot")
    print("   Press 'd' for debug info")
    print("="*60 + "\n")
    
    try:
        while True:
            # Get frames from RealSense
            rgb_frame, depth_map, success = realsense.get_aligned_frames()
            
            if not success:
                print("Failed to get frames")
                break
            
            # Update tracker with numpy arrays
            targets = tracker.update(rgb_frame, depth_map)
            
            # Get locked target (person wearing target color)
            locked_target = tracker.get_locked_target()
            
            # Calculate display FPS
            frame_count += 1
            if frame_count % 30 == 0:
                now = time.time()
                fps_display = 30 / (now - last_time)
                last_time = now
            
            # Prepare display frame
            display_frame = rgb_frame.copy()
            
            # Draw tracking information on frame
            for track_id, target in targets.items():
                # Draw bounding box
                bbox = target['bbox']
                color = (0, 255, 0) if target['is_locked'] else (0, 255, 255)
                cv2.rectangle(display_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                
                # Draw label with ID and depth
                label = f"ID:{track_id} Z:{target['z']:.2f}m"
                if target['is_locked']:
                    label += " [LOCKED]"
                
                cv2.putText(display_frame, label, 
                           (bbox[0], bbox[1] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Draw center point
                center_x = int((bbox[0] + bbox[2]) / 2)
                center_y = int((bbox[1] + bbox[3]) / 2)
                # cv2.circle(display_frame, (center_x, center_y), 5, (0, 0, 255), -1)
            
            # Display locked target information prominently
            if locked_target:
                # Draw large text at top
                info = f"🔒 LOCKED TARGET: ID {locked_target['id']} | X:{locked_target['x']:.2f}m Y:{locked_target['y']:.2f}m Z:{locked_target['z']:.2f}m"
                cv2.putText(display_frame, info, (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Print to console (rate limited)
                if frame_count % 10 == 0:
                    print(f"🎯 Locked Target ID:{locked_target['id']} | "
                          f"X:{locked_target['x']:.2f}m | "
                          f"Y:{locked_target['y']:.2f}m | "
                          f"Z:{locked_target['z']:.2f}m | "
                          f"Matches:{locked_target['color_match_count']}/5")
            
            # Add overlay info
            overlay = display_frame.copy()
            cv2.rectangle(overlay, (0, 0), (250, 80), (0, 0, 0), -1)
            display_frame = cv2.addWeighted(overlay, 0.3, display_frame, 0.7, 0)
            
            # Display statistics
            cv2.putText(display_frame, f"FPS: {fps_display:.1f}", (10, 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Targets: {len(targets)}", (10, 45),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(display_frame, f"Locked: {1 if locked_target else 0}", (10, 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Person Tracking', display_frame)
            
            # Key controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n🛑 Stopping tracking...")
                break
            elif key == ord('s'):
                # Save snapshot
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(f"snapshot_{timestamp}.jpg", display_frame)
                print(f"📸 Snapshot saved: snapshot_{timestamp}.jpg")
            elif key == ord('d'):
                # Print debug info
                print(f"\n📊 Debug Info:")
                print(f"   Tracker FPS: {tracker.get_fps():.1f}")
                print(f"   Display FPS: {fps_display:.1f}")
                print(f"   Total targets: {len(targets)}")
                for tid, t in targets.items():
                    print(f"   Target {tid}: Locked={t['is_locked']}, Matches={t['color_match_count']}/5, Z={t['z']:.2f}m")
            
    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    
    finally:
        # Cleanup
        realsense.stop()
        cv2.destroyAllWindows()
        print("✓ Cleanup complete")


if __name__ == "__main__":
    main()