"""
Optional utilities for pose concatenation and visualization.
Separate from the main lookup system to keep it focused on lookup functionality.
"""

from typing import List, Tuple
import numpy as np
from pose_format import Pose
from pose_format.pose_visualizer import PoseVisualizer
from pose_format.utils.generic import reduce_holistic, correct_wrists, pose_normalization_info, normalize_pose_size


# Import smooth_concatenate_poses if available
try:
    from smoothing import smooth_concatenate_poses
    HAS_SMOOTHING = True
except ImportError:
    HAS_SMOOTHING = False
    print("Warning: smooth_concatenate_poses not available. Using basic concatenation.")


class ConcatenationSettings:
    """Settings for pose concatenation."""
    is_reduce_holistic = True


def normalize_pose(pose: Pose) -> Pose:
    """Normalize a pose using its header information."""
    return pose.normalize(pose_normalization_info(pose.header))


def get_signing_boundary(pose: Pose, wrist_index: int, elbow_index: int) -> Tuple[int, int]:
    """
    Detect the start and end frames of active signing.
    
    Args:
        pose: Pose object
        wrist_index: Index of wrist keypoint
        elbow_index: Index of elbow keypoint
    
    Returns:
        Tuple of (start_frame, end_frame)
    """
    pose_length = len(pose.body.data)
    wrist_exists = pose.body.confidence[:, 0, wrist_index] > 0
    first_non_zero_index = np.argmax(wrist_exists).tolist()
    last_non_zero_index = pose_length - np.argmax(wrist_exists[::-1])
    
    wrist_y = pose.body.data[:, 0, wrist_index, 1]
    elbow_y = pose.body.data[:, 0, elbow_index, 1]
    wrist_above_elbow = wrist_y < elbow_y
    
    if not np.any(wrist_above_elbow):
        return None, None
    
    first_active_frame = np.argmax(wrist_above_elbow).tolist()
    last_active_frame = pose_length - np.argmax(wrist_above_elbow[::-1])
    
    return (max(first_non_zero_index, first_active_frame - 5),
            min(last_non_zero_index, last_active_frame + 5))


def trim_pose(pose: Pose, start: bool = True, end: bool = True) -> Pose:
    """
    Trim a pose to only include active signing frames.
    
    Args:
        pose: Pose object to trim
        start: Whether to trim the start
        end: Whether to trim the end
    
    Returns:
        Trimmed pose
    """
    if len(pose.body.data) == 0:
        raise ValueError("Cannot trim an empty pose")
    
    first_frames = []
    last_frames = []
    hands = ["LEFT", "RIGHT"]
    
    for hand in hands:
        try:
            wrist_index = pose.header._get_point_index("POSE_LANDMARKS", f"{hand}_WRIST")
            elbow_index = pose.header._get_point_index("POSE_LANDMARKS", f"{hand}_ELBOW")
            boundary_start, boundary_end = get_signing_boundary(pose, wrist_index, elbow_index)
            
            if boundary_start is not None:
                first_frames.append(boundary_start)
            if boundary_end is not None:
                last_frames.append(boundary_end)
        except:
            # If landmarks not found, skip this hand
            continue
    
    if len(first_frames) == 0:
        return pose
    
    first_frame = min(first_frames)
    last_frame = max(last_frames)
    
    if not start:
        first_frame = 0
    if not end:
        last_frame = len(pose.body.data)
    
    # Create new pose with trimmed data
    pose.body.data = pose.body.data[first_frame:last_frame]
    pose.body.confidence = pose.body.confidence[first_frame:last_frame]
    
    return pose


def basic_concatenate_poses(poses: List[Pose]) -> Pose:
    """
    Basic pose concatenation without smoothing.
    
    Args:
        poses: List of Pose objects to concatenate
    
    Returns:
        Concatenated Pose object
    """
    if len(poses) == 0:
        raise ValueError("Cannot concatenate empty list of poses")
    
    if len(poses) == 1:
        return poses[0]
    
    # Start with the first pose
    result = poses[0]
    
    # Concatenate subsequent poses
    for pose in poses[1:]:
        # Ensure FPS matches
        if pose.body.fps != result.body.fps:
            print(f"Warning: FPS mismatch ({result.body.fps} vs {pose.body.fps})")
        
        # Concatenate data arrays
        result.body.data = np.concatenate([result.body.data, pose.body.data], axis=0)
        result.body.confidence = np.concatenate([result.body.confidence, pose.body.confidence], axis=0)
    
    return result


def concatenate_poses(poses: List[Pose], trim: bool = True, reduce_holistic: bool = True) -> Pose:
    """
    Concatenate multiple poses with optional preprocessing.
    
    Args:
        poses: List of Pose objects to concatenate
        trim: Whether to trim poses to active signing regions
        reduce_holistic: Whether to reduce holistic pose data
    
    Returns:
        Concatenated and processed Pose object
    """
    if len(poses) == 0:
        raise ValueError("Cannot concatenate empty list of poses")
    
    if len(poses) == 1:
        return poses[0]
    
    # Reduce holistic if enabled
    if reduce_holistic and ConcatenationSettings.is_reduce_holistic:
        print('Reducing poses...')
        try:
            poses = [reduce_holistic(p) for p in poses]
        except Exception as e:
            print(f"Warning: Could not reduce holistic poses: {e}")
    
    # Normalize poses
    print('Normalizing poses...')
    try:
        poses = [normalize_pose(p) for p in poses]
    except Exception as e:
        print(f"Warning: Could not normalize poses: {e}")
    
    # Trim poses if enabled
    if trim:
        print('Trimming poses...')
        try:
            poses = [trim_pose(p, i > 0, i < len(poses) - 1) for i, p in enumerate(poses)]
        except Exception as e:
            print(f"Warning: Could not trim poses: {e}")
    
    # Concatenate with smoothing if available, otherwise use basic concatenation
    if HAS_SMOOTHING:
        print('Smooth concatenating poses...')
        pose = smooth_concatenate_poses(poses)
    else:
        print('Basic concatenating poses...')
        pose = basic_concatenate_poses(poses)
    
    # Correct wrists
    print('Correcting wrists...')
    try:
        pose = correct_wrists(pose)
    except Exception as e:
        print(f"Warning: Could not correct wrists: {e}")
    
    # Scale the pose
    print('Scaling pose...')
    try:
        normalize_pose_size(pose)
    except Exception as e:
        print(f"Warning: Could not scale pose: {e}")
    
    return pose


def visualize_pose(pose: Pose, output_path: str = "output.mp4"):
    """
    Create a visualization video of a pose.
    
    Args:
        pose: Pose object to visualize
        output_path: Path to save the video
    """
    print(f"Generating video: {output_path}")
    print(f"  Frames: {len(pose.body.data)}")
    print(f"  FPS: {pose.body.fps}")
    print(f"  Duration: {len(pose.body.data) / pose.body.fps:.2f} seconds")
    
    visualizer = PoseVisualizer(pose)
    visualizer.save_video(output_path, visualizer.draw())
    
    print(f"✓ Video saved: {output_path}")


def visualize_pose_sequence(poses: List[Pose], output_path: str = "sequence_output.mp4", 
                            concatenate: bool = True, **concat_kwargs):
    """
    Visualize a sequence of poses.
    
    Args:
        poses: List of Pose objects
        output_path: Path to save the video
        concatenate: Whether to concatenate poses before visualization
        **concat_kwargs: Additional arguments for concatenate_poses
    """
    if len(poses) == 0:
        raise ValueError("Cannot visualize empty list of poses")
    
    if concatenate:
        print(f"\nCombining {len(poses)} poses...")
        combined_pose = concatenate_poses(poses, **concat_kwargs)
        visualize_pose(combined_pose, output_path)
    else:
        # Visualize each pose separately
        for i, pose in enumerate(poses):
            filename = output_path.replace(".mp4", f"_{i+1}.mp4")
            visualize_pose(pose, filename)


# Example usage
if __name__ == "__main__":
    print("This is a utility module for pose concatenation and visualization.")
    print("Import it in your code to use these functions.")
    print("\nExample usage:")
    print("  from pose_utils import concatenate_poses, visualize_pose")
    print("  combined = concatenate_poses(poses)")
    print("  visualize_pose(combined, 'output.mp4')")