from collections import deque
import os
import time
import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarksConnections, RunningMode
import numpy as np
import pandas as pd

from joint_evaluation import (
    ANGLE_LABELS,
    JOINT_BONE_MAP,
    JOINT_LANDMARK_MAP,
    evaluate_all_joints,
    generate_pose_targets,
    load_pose_targets,
)
from setup_and_joint_extraction import extract_pose_angles
from pose_classifier import train_and_evaluate

MODEL_ARTIFACT_PATH = "pose_svm_classifier.joblib"
POSE_LANDMARKER_TASK = "pose_landmarker.task"
CSV_DATA_PATH = "joint_angles.csv"
TARGET_ANGLES_CSV = "pose_target_angles.csv"

# Joint correction tolerance (in degrees)
ANGLE_TOLERANCE_DEG = 30.0

# Transition gating & smoothing parameters
CONFIDENCE_THRESHOLD = 0.60
STABILITY_WINDOW = 6
MIN_STABLE_FRAMES = 4
ANGLE_EMA_ALPHA = 0.35


class TransitionGate:
    """
    Combines probability thresholding with a sliding-window frame consensus
    so brief movement transitions between poses do not trigger false labels.
    """

    def __init__(
        self,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        window_size: int = STABILITY_WINDOW,
        min_consistent_frames: int = MIN_STABLE_FRAMES,
    ):
        self.confidence_threshold = confidence_threshold
        self.min_consistent_frames = min_consistent_frames
        self.history = deque(maxlen=window_size)
        self.confirmed_pose = "Transition / Ready"

    def update(self, raw_pose: str, confidence: float):
        candidate = raw_pose if confidence >= self.confidence_threshold else "Transition"
        self.history.append(candidate)

        if candidate != "Transition" and self.history.count(candidate) >= self.min_consistent_frames:
            self.confirmed_pose = candidate
        elif self.history.count("Transition") >= self.min_consistent_frames:
            self.confirmed_pose = "Transition"

        return self.confirmed_pose, confidence


def get_incorrect_landmarks_and_bones(eval_results: dict):
    """
    Collects MediaPipe landmark indices and bone pairs belonging to any joint
    whose deviation exceeded ANGLE_TOLERANCE_DEG.
    """
    bad_landmarks = set()
    bad_bones = set()

    for joint_name, res in eval_results.items():
        if not res["is_correct"]:
            if joint_name in JOINT_LANDMARK_MAP:
                bad_landmarks.add(JOINT_LANDMARK_MAP[joint_name])
            for u, v in JOINT_BONE_MAP.get(joint_name, ()):
                bad_bones.add((min(u, v), max(u, v)))

    return bad_landmarks, bad_bones


def draw_pose_skeleton(
    frame_bgr: np.ndarray,
    normalized_landmarks,
    is_confirmed_pose: bool,
    eval_results: dict | None = None,
):
    """
    Draws skeleton bones and joint nodes. Correct joints are rendered in green;
    joints exceeding ANGLE_TOLERANCE_DEG are highlighted in red.
    """
    h, w, _ = frame_bgr.shape

    green_color = (72, 219, 112)   # BGR: Aligned
    amber_color = (0, 195, 255)    # BGR: Transition / Unconfirmed
    red_color = (40, 40, 245)      # BGR: Misaligned (> tolerance)
    white_border = (255, 255, 255)

    bad_landmarks, bad_bones = (
        get_incorrect_landmarks_and_bones(eval_results)
        if (is_confirmed_pose and eval_results)
        else (set(), set())
    )

    points_px = {}
    for idx, lm in enumerate(normalized_landmarks):
        visibility = getattr(lm, "visibility", 1.0)
        if visibility is not None and visibility < 0.5:
            continue
        points_px[idx] = (int(lm.x * w), int(lm.y * h))

    # Draw bone segments
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        start_idx, end_idx = connection.start, connection.end
        if start_idx in points_px and end_idx in points_px:
            edge_key = (min(start_idx, end_idx), max(start_idx, end_idx))
            if not is_confirmed_pose:
                seg_color = amber_color
                thickness = 3
            elif edge_key in bad_bones:
                seg_color = red_color
                thickness = 4
            else:
                seg_color = green_color
                thickness = 3

            cv2.line(frame_bgr, points_px[start_idx], points_px[end_idx], seg_color, thickness, cv2.LINE_AA)

    # Draw torso midline if torso_alignment is out of tolerance
    if is_confirmed_pose and eval_results and not eval_results["torso_alignment"]["is_correct"]:
        if all(k in points_px for k in (11, 12, 23, 24)):
            mid_sh = (
                (points_px[11][0] + points_px[12][0]) // 2,
                (points_px[11][1] + points_px[12][1]) // 2,
            )
            mid_hp = (
                (points_px[23][0] + points_px[24][0]) // 2,
                (points_px[23][1] + points_px[24][1]) // 2,
            )
            cv2.line(frame_bgr, mid_sh, mid_hp, red_color, 4, cv2.LINE_AA)

    # Draw joint circles (larger red markers on incorrect joints)
    for idx, (cx, cy) in points_px.items():
        if idx >= 11:
            if not is_confirmed_pose:
                node_color = amber_color
                radius = 5
            elif idx in bad_landmarks:
                node_color = red_color
                radius = 8
            else:
                node_color = green_color
                radius = 5

            cv2.circle(frame_bgr, (cx, cy), radius, node_color, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (cx, cy), radius, white_border, 1, cv2.LINE_AA)


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    pose_label: str,
    confidence: float,
    fps: float,
    correction_messages: list[str],
    tolerance: float,
):
    """Renders top pose status banner and on-screen corrective feedback panel."""
    h, w, _ = frame_bgr.shape
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (0, 0), (w, 85), (24, 28, 36), -1)
    cv2.addWeighted(overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)

    is_active = pose_label not in ("No Person Detected", "Transition", "Transition / Ready")
    status_color = (80, 230, 120) if is_active else (0, 200, 255)

    cv2.putText(
        frame_bgr,
        f"Pose: {pose_label}",
        (20, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        status_color,
        2,
        cv2.LINE_AA,
    )

    subtitle = (
        f"Conf: {confidence:.1%}  |  Tol: +/-{tolerance:.0f} deg  |  FPS: {fps:.1f}  |  'F' fullscreen  |  'Q' quit"
        if confidence > 0
        else f"FPS: {fps:.1f}  |  Step fully into frame  |  'F' fullscreen  |  'Q' quit"
    )
    cv2.putText(
        frame_bgr,
        subtitle,
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (215, 220, 228),
        1,
        cv2.LINE_AA,
    )

    # Render corrective feedback box when a pose is confirmed
    if is_active:
        panel_overlay = frame_bgr.copy()
        if correction_messages:
            box_height = 38 + 28 * len(correction_messages)
            cv2.rectangle(panel_overlay, (15, 98), (430, 98 + box_height), (24, 28, 36), -1)
            cv2.addWeighted(panel_overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)

            cv2.putText(
                frame_bgr,
                "Alignment Corrections:",
                (28, 124),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (90, 90, 255),
                2,
                cv2.LINE_AA,
            )
            for i, msg in enumerate(correction_messages):
                y_pos = 152 + i * 28
                cv2.putText(
                    frame_bgr,
                    f"- {msg}",
                    (28, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (240, 240, 245),
                    1,
                    cv2.LINE_AA,
                )
        else:
            cv2.rectangle(panel_overlay, (15, 98), (360, 140), (24, 28, 36), -1)
            cv2.addWeighted(panel_overlay, 0.78, frame_bgr, 0.22, 0, frame_bgr)
            cv2.putText(
                frame_bgr,
                "Form Aligned (All Joints OK)",
                (28, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (80, 230, 120),
                2,
                cv2.LINE_AA,
            )


def load_or_train_classifier():
    if os.path.exists(MODEL_ARTIFACT_PATH):
        return joblib.load(MODEL_ARTIFACT_PATH)
    print(f"'{MODEL_ARTIFACT_PATH}' not found. Training classifier from '{CSV_DATA_PATH}'...")
    return train_and_evaluate(CSV_DATA_PATH, MODEL_ARTIFACT_PATH)


def run_webcam_app(camera_index: int = 0, tolerance_deg: float = ANGLE_TOLERANCE_DEG):
    artifact = load_or_train_classifier()
    clf = artifact["model"]
    feature_cols = artifact["feature_cols"]
    classes = artifact["classes"]

    if not os.path.exists(TARGET_ANGLES_CSV):
        print(f"'{TARGET_ANGLES_CSV}' not found. Generating pose targets from '{CSV_DATA_PATH}'...")
        generate_pose_targets(CSV_DATA_PATH, TARGET_ANGLES_CSV)

    pose_targets = load_pose_targets(TARGET_ANGLES_CSV, CSV_DATA_PATH)

    base_options = mp.tasks.BaseOptions(model_asset_path=POSE_LANDMARKER_TASK)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}.")

    gate = TransitionGate()
    smoothed_angles = None
    prev_time = time.perf_counter()

    window_name = "Yoga Pose Classifier & Joint Coach"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    is_fullscreen = False

    with PoseLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame_bgr = cap.read()
            if not ret:
                break

            frame_bgr = cv2.flip(frame_bgr, 1)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            timestamp_ms = int(time.perf_counter() * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            display_pose = "No Person Detected"
            display_conf = 0.0
            correction_messages = []
            eval_results = None

            if result.pose_landmarks:
                norm_landmarks = result.pose_landmarks[0]
                world_landmarks = (
                    result.pose_world_landmarks[0]
                    if result.pose_world_landmarks
                    else norm_landmarks
                )

                coords_3d = tuple((lm.x, lm.y, lm.z) for lm in world_landmarks)
                raw_angles = np.array(extract_pose_angles(coords_3d), dtype=np.float64)

                if smoothed_angles is None:
                    smoothed_angles = raw_angles
                else:
                    smoothed_angles = (
                        ANGLE_EMA_ALPHA * raw_angles
                        + (1.0 - ANGLE_EMA_ALPHA) * smoothed_angles
                    )

                feature_df = pd.DataFrame([smoothed_angles], columns=feature_cols)
                probs = clf.predict_proba(feature_df)[0]
                best_idx = int(np.argmax(probs))
                raw_pose = classes[best_idx]
                raw_conf = float(probs[best_idx])

                display_pose, display_conf = gate.update(raw_pose, raw_conf)
                is_confirmed = display_pose not in ("Transition", "Transition / Ready")

                if is_confirmed and display_pose in pose_targets:
                    user_angle_dict = dict(zip(ANGLE_LABELS, smoothed_angles))
                    eval_results = evaluate_all_joints(
                        user_angle_dict,
                        pose_targets[display_pose],
                        tolerance=tolerance_deg,
                    )

                    # Sort incorrect joints by largest degree error first; show top 4 on HUD
                    incorrect_items = sorted(
                        (res for res in eval_results.values() if not res["is_correct"]),
                        key=lambda item: item["error_deg"],
                        reverse=True,
                    )
                    correction_messages = [item["message"] for item in incorrect_items[:4]]

                draw_pose_skeleton(frame_bgr, norm_landmarks, is_confirmed, eval_results)
            else:
                smoothed_angles = None
                gate.history.clear()

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_hud_overlay(
                frame_bgr,
                display_pose,
                display_conf,
                fps,
                correction_messages,
                tolerance_deg,
            )
            cv2.imshow(window_name, frame_bgr)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("f"):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_webcam_app(camera_index=0, tolerance_deg=ANGLE_TOLERANCE_DEG)