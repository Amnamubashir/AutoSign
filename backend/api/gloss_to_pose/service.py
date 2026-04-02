import os
import uuid

from .simple_gloss_to_pose_lookup import SimplePoseLookup
from .pose_utils import concatenate_poses, visualize_pose

# 🔹 Configure paths properly
CSV_PATH = os.path.join(
    os.path.dirname(__file__),
    "psl_gloss_pose_csv.csv"
)

POSE_DIR = os.path.join(
    os.path.dirname(__file__),
    "poses"
)

# 🔹 Load lookup once (not every request)
lookup = SimplePoseLookup(
    csv_path=CSV_PATH,
    pose_directory=POSE_DIR
)


def generate_pose_video_from_gloss(gloss_text, media_root):
    """
    Convert gloss string → pose video filename
    """

    # 1️⃣ Lookup pose sequence
    poses = lookup.lookup_sentence(gloss_text)

    # 2️⃣ Concatenate poses
    combined_pose = concatenate_poses(poses)

    # 3️⃣ Generate unique filename
    filename = f"pose_{uuid.uuid4().hex}.mp4"
    output_path = os.path.join(media_root, filename)

    # 4️⃣ Visualize and save video
    visualize_pose(combined_pose, output_path)

    return filename