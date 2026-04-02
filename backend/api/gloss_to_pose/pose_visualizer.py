
#Working with .pose Files in Python
#Load a .pose File
#python
from pose_format import Pose

# Load the pose file
with open("poses of airport/FIRST_HALF_161-AIR-CRASH.pose", "rb") as f:
    pose = Pose.read(f.read())

# Access pose data
numpy_data = pose.body.data  # Shape: (frames, people, joints, dimensions)
confidence = pose.body.confidence

print(f"Frames: {pose.body.data.shape[0]}")
print(f"People: {pose.body.data.shape[1]}")
print(f"Joints: {pose.body.data.shape[2]}")
print(f"Dimensions: {pose.body.data.shape[3]}")

#Normalize Pose Data

# Normalize by shoulder width (recommended for sign language)
#pose.normalize(pose.header.normalization_info(
#    p1=("pose_keypoints_2d", "RShoulder"),
#    p2=("pose_keypoints_2d", "LShoulder")
#))

# Or use automatic normalization
#pose.normalize()

#Visualize Pose
#python
from pose_format.pose_visualizer import PoseVisualizer

# Create visualizer
v = PoseVisualizer(pose)

# Save as video
v.save_video("output.mp4", v.draw())

# Or overlay on original video
#v.save_video("overlay.mp4", v.draw_on_video("original.mp4"))
