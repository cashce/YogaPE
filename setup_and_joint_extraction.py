import cv2
import os
import csv
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python.vision import RunningMode
from mediapipe.tasks.python.vision import PoseLandmarker
from mediapipe.tasks.python import vision

# MediaPipe BlazePose 33-landmark indices needed for kinematic angles
LANDMARK_IDX = {
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Ordered labels corresponding to each tuple stored in joint_angles[pose_name]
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

# Helper method for calculating interior angle measures from 3 coordinates
def get_angle_measure(target, left, right):
    v1 = np.asarray(left, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    v2 = np.asarray(right, dtype=np.float64) - np.asarray(target, dtype=np.float64)

    norm_product = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm_product < 1e-8:
        return 0.0

    cosine_angle = np.dot(v1, v2) / norm_product
    angle_rad = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return float(np.degrees(angle_rad))

def extract_pose_angles(landmarks):
    """
    Extracts all 9 target joint and alignment angles from a 33-point landmark list.
    `landmarks` is an indexable sequence of (x, y, z) coordinate tuples.
    """
    pts = {name: np.array(landmarks[idx], dtype=np.float64) for name, idx in LANDMARK_IDX.items()}

    # 1. Elbows: Shoulder – Elbow – Wrist
    left_elbow = get_angle_measure(pts["left_elbow"], pts["left_shoulder"], pts["left_wrist"])
    right_elbow = get_angle_measure(pts["right_elbow"], pts["right_shoulder"], pts["right_wrist"])

    # 2. Knees: Hip – Knee – Ankle
    left_knee = get_angle_measure(pts["left_knee"], pts["left_hip"], pts["left_ankle"])
    right_knee = get_angle_measure(pts["right_knee"], pts["right_hip"], pts["right_ankle"])

    # 3. Hips: Shoulder – Hip – Knee
    left_hip = get_angle_measure(pts["left_hip"], pts["left_shoulder"], pts["left_knee"])
    right_hip = get_angle_measure(pts["right_hip"], pts["right_shoulder"], pts["right_knee"])

    # 4. Shoulders: Hip – Shoulder – Elbow
    left_shoulder = get_angle_measure(pts["left_shoulder"], pts["left_hip"], pts["left_elbow"])
    right_shoulder = get_angle_measure(pts["right_shoulder"], pts["right_hip"], pts["right_elbow"])

    # 5. Torso Alignment: Vertical line to Hip – Shoulder vector
    # MediaPipe's +Y axis points downward, so (0, -1, 0) represents straight up.
    mid_hip = (pts["left_hip"] + pts["right_hip"]) / 2.0
    mid_shoulder = (pts["left_shoulder"] + pts["right_shoulder"]) / 2.0
    vertical_point = mid_hip + np.array([0.0, -1.0, 0.0])
    torso_alignment = get_angle_measure(mid_hip, mid_shoulder, vertical_point)

    return (
        left_elbow,
        right_elbow,
        left_knee,
        right_knee,
        left_hip,
        right_hip,
        left_shoulder,
        right_shoulder,
        torso_alignment,
    )

# exports joint angles as a csv file for training and testing classifier
def export_joint_angles(joint_angles, angle_labels, output_path="joint_angles.csv"):
    """
    Exports the extracted joint_angles dictionary to a CSV or JSON file
    based on the extension of `output_path`.

    Args:
        joint_angles (dict): {pose_name: ((angle_1, angle_2, ...), ...)}
        angle_labels (tuple): Ordered names corresponding to each angle index.
        output_path (str): Destination file path ending in '.csv'.
    """
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    
    header = ["pose_label", "sample_index", *angle_labels]
    # newline="" prevents extra blank lines between rows on Windows
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for pose_name, samples in joint_angles.items():
            for idx, angles in enumerate(samples):
                writer.writerow([pose_name, idx, *(round(a, 4) for a in angles)])

    print(f"Exported joint angles to {os.path.abspath(output_path)}")

# Purpose: Load in image data for kinematic model creation and convert images to grayscale
def main():
    # Define the target poses
    target_folders = [
    #"Adho Mukha Svanasana", // color channel issue
    "Bakasana",
    "Halasana",
    "Trikonasana",
    "Ustrasana",
    "Utthita Parsvakonasana",
    "Virabhadrasana One",
    "Virabhadrasana Two",
    "Vrksasana"
    ]
    # Structure : {Pose1 : (((x1,y1,z1), (x2,y2,z2), ...), ((x1,y1,z1),...), ...), ...}
    joint_coords= {}

    # Structure : {Pose1 : ((angle1, angle2, ...), (angle1, angle2, ...), ...), ...}
    joint_angles = {}

    # Get folder path TODO: this is hardcoded that is bad
    path = "C:/Users/cecas/OneDrive/Desktop/Yoga_Pose_Data"
    
    # create PoseLandmarker obj
    base_options = mp.tasks.BaseOptions(model_asset_path='pose_landmarker.task')

    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=RunningMode.IMAGE,
        num_poses = 1
    )

    base_data_dir = os.path.join(
        os.path.expanduser("~"), "OneDrive", "Desktop", "Yoga_Pose_Data"
    )
    
    # Extract joint information using mediapipe-blazepose
    with PoseLandmarker.create_from_options(options) as pose:
        for pose_name in target_folders:
            folder_path = os.path.join("Yoga_Pose_Data", pose_name)
            if not os.path.isdir(folder_path):
                print(f"Directory not found: {folder_path}")
                continue

            pose_coords_list = []
            pose_angles_list = []
            
            # Read in images from disk and get joint coordinates
            for file in os.listdir(folder_path):
                img = mp.Image.create_from_file(os.path.join(folder_path, file))
                detection_result = pose.detect(img)
                
                # Exclude cases where person is not detected
                if not detection_result.pose_landmarks:
                    print(f"Person not detected in image at location {folder_path}")
                    continue;
                # Get desired coordinates and add to dictionary
                #print("coords are saved :)")
                raw_landmarks = (
                        detection_result.pose_world_landmarks[0]
                        if detection_result.pose_world_landmarks
                        else detection_result.pose_landmarks[0]
                    )

                frame_coords = tuple((lm.x, lm.y, lm.z) for lm in raw_landmarks)
                frame_angles = extract_pose_angles(frame_coords)

                pose_coords_list.append(frame_coords)
                pose_angles_list.append(frame_angles)

            # Convert lists to tuples to match your target nested-tuple schema
            joint_coords[pose_name] = tuple(pose_coords_list)
            joint_angles[pose_name] = tuple(pose_angles_list)
            print(f"Saved {len(pose_angles_list)} samples for {pose_name}.\n")

    # Quick verification printout for the first processed sample
    for pose_name, angles_collection in joint_angles.items():
        if angles_collection:
            print(f"Sample angles for {pose_name}:")
            for label, value in zip(ANGLE_LABELS, angles_collection[0]):
                print(f"  {label:18s}: {value:.2f}°")

    export_joint_angles(joint_angles, ANGLE_LABELS)


if __name__ == "__main__":
    main()