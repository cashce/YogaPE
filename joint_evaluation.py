import os
import pandas as pd

ANGLE_LABELS = (
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "torso_alignment",
)

# Maps each angle metric to its primary MediaPipe landmark vertex index
JOINT_LANDMARK_MAP = {
    "left_elbow": 13,
    "right_elbow": 14,
    "left_knee": 25,
    "right_knee": 26,
    "left_hip": 23,
    "right_hip": 24,
    "left_shoulder": 11,
    "right_shoulder": 12,
    # Torso alignment spans mid-shoulder to mid-hip (landmarks 11, 12, 23, 24)
}

# Maps each angle metric to the skeleton bone segments (start_idx, end_idx) to highlight
JOINT_BONE_MAP = {
    "left_elbow": ((11, 13), (13, 15)),
    "right_elbow": ((12, 14), (14, 16)),
    "left_knee": ((23, 25), (25, 27)),
    "right_knee": ((24, 26), (26, 28)),
    "left_hip": ((11, 23), (23, 25)),
    "right_hip": ((12, 24), (24, 26)),
    "left_shoulder": ((23, 11), (11, 13)),
    "right_shoulder": ((24, 12), (12, 14)),
    "torso_alignment": ((11, 23), (12, 24), (11, 12), (23, 24)),
}


def generate_pose_targets(
    raw_csv_path: str = "joint_angles_2.csv",
    output_csv_path: str = "pose_target_angles.csv",
) -> pd.DataFrame:
    """
    Averages each joint angle measure grouped by pose_label and saves to CSV.
    """
    df = pd.read_csv(raw_csv_path)
    avg_df = df.groupby("pose_label")[list(ANGLE_LABELS)].mean().round(4).reset_index()
    avg_df.to_csv(output_csv_path, index=False)
    return avg_df


def load_pose_targets(
    target_csv_path: str = "pose_target_angles.csv",
    fallback_raw_csv: str = "joint_angles_2.csv",
) -> dict:
    """
    Loads averaged target angles as {pose_label: {joint_name: target_deg}}.
    Generates `target_csv_path` automatically if it does not exist yet.
    """
    if os.path.exists(target_csv_path):
        avg_df = pd.read_csv(target_csv_path)
    elif os.path.exists(fallback_raw_csv):
        avg_df = generate_pose_targets(fallback_raw_csv, target_csv_path)
    else:
        raise FileNotFoundError(
            f"Neither '{target_csv_path}' nor '{fallback_raw_csv}' was found."
        )

    targets = {}
    for _, row in avg_df.iterrows():
        pose = row["pose_label"]
        targets[pose] = {col: float(row[col]) for col in ANGLE_LABELS}
    return targets


# 1. Knees / Elbows (Hinge joints: Shoulder-Elbow-Wrist, Hip-Knee-Ankle)
def evaluate_hinge_joint_angle(user_angle: float, target_angle: float, tolerance: float):
    delta = user_angle - target_angle

    if abs(delta) <= tolerance:
        return "CORRECT", 0.0
    elif delta < -tolerance:
        # User angle is too acute (e.g., 60° vs target 90°)
        return "EXTEND", abs(delta)
    else:
        # User angle is too obtuse (e.g., 120° vs target 90°)
        return "FLEX", abs(delta)


# 2. Hips (Shoulder-Hip-Knee angle)
def evaluate_hip_joint_angle(user_angle: float, target_angle: float, tolerance: float):
    delta = user_angle - target_angle

    if abs(delta) <= tolerance:
        return "CORRECT", 0.0
    elif delta < -tolerance:
        # Torso and thigh are folded too close together
        return "OPEN_HIP", abs(delta)
    else:
        # Hip angle is too wide / open
        return "FOLD_HIP", abs(delta)


# 3. Shoulders (Hip-Shoulder-Elbow angle)
def evaluate_shoulder_joint_angle(user_angle: float, target_angle: float, tolerance: float):
    delta = user_angle - target_angle

    if abs(delta) <= tolerance:
        return "CORRECT", 0.0
    elif delta < -tolerance:
        # Arm is positioned too low relative to torso
        return "RAISE_ARM", abs(delta)
    else:
        # Arm is raised too high relative to torso
        return "LOWER_ARM", abs(delta)


# 4. Torso Alignment (Vertical line to Hip-Shoulder vector)
def evaluate_torso_alignment(user_angle: float, target_angle: float, tolerance: float):
    delta = user_angle - target_angle

    if abs(delta) <= tolerance:
        return "CORRECT", 0.0
    elif delta < -tolerance:
        # Torso is too upright compared to target lean/inversion
        return "LEAN_MORE", abs(delta)
    else:
        # Torso is leaning or tilting too far from vertical
        return "UPRIGHT_TORSO", abs(delta)


def format_correction_message(joint_name: str, status: str, error_deg: float) -> str:
    """Converts a joint evaluation status into a concise, human-readable instruction."""
    readable_joint = joint_name.replace("_", " ").title()
    action_templates = {
        "EXTEND": f"Straighten {readable_joint} (+{error_deg:.0f} deg)",
        "FLEX": f"Bend {readable_joint} (-{error_deg:.0f} deg)",
        "OPEN_HIP": f"Open {readable_joint} wider (+{error_deg:.0f} deg)",
        "FOLD_HIP": f"Hinge {readable_joint} deeper (-{error_deg:.0f} deg)",
        "RAISE_ARM": f"Raise {readable_joint} higher (+{error_deg:.0f} deg)",
        "LOWER_ARM": f"Lower {readable_joint} slightly (-{error_deg:.0f} deg)",
        "LEAN_MORE": f"Tilt Torso deeper (+{error_deg:.0f} deg)",
        "UPRIGHT_TORSO": f"Bring Torso more upright (-{error_deg:.0f} deg)",
    }
    return action_templates.get(status, f"Adjust {readable_joint} ({error_deg:.0f} deg)")


def evaluate_all_joints(
    user_angles: dict,
    target_angles: dict,
    tolerance: float = 15.0,
) -> dict:
    """
    Evaluates all 9 measured angles against target pose averages.

    Returns:
        dict mapping joint_name -> {
            "status": str,
            "error_deg": float,
            "is_correct": bool,
            "message": str,
        }
    """
    results = {}

    for joint_name in ANGLE_LABELS:
        user_val = user_angles[joint_name]
        target_val = target_angles[joint_name]

        if "elbow" in joint_name or "knee" in joint_name:
            status, error_deg = evaluate_hinge_joint_angle(user_val, target_val, tolerance)
        elif "hip" in joint_name:
            status, error_deg = evaluate_hip_joint_angle(user_val, target_val, tolerance)
        elif "shoulder" in joint_name:
            status, error_deg = evaluate_shoulder_joint_angle(user_val, target_val, tolerance)
        elif joint_name == "torso_alignment":
            status, error_deg = evaluate_torso_alignment(user_val, target_val, tolerance)
        else:
            status, error_deg = evaluate_hinge_joint_angle(user_val, target_val, tolerance)

        is_correct = status == "CORRECT"
        message = "" if is_correct else format_correction_message(joint_name, status, error_deg)

        results[joint_name] = {
            "status": status,
            "error_deg": error_deg,
            "is_correct": is_correct,
            "message": message,
        }

    return results