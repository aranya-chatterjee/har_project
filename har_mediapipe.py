"""
Skeleton Detection + Human Activity Recognition
Uses MediaPipe Pose (Tasks API, v0.10+) to detect 33 body landmarks,
then applies rule-based geometry to classify what the person is doing.

Run:
    python har_mediapipe.py                     # webcam (default)
    python har_mediapipe.py --source video.mp4  # video file
    python har_mediapipe.py --source 0          # explicit camera index

Requirements:
    pip install mediapipe opencv-python numpy
    Download pose_landmarker_lite.task from:
    https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
    and place it next to this script as pose_landmarker.task
"""

import cv2
import mediapipe as mp
import numpy as np
import argparse
import time
import os
from collections import deque, Counter

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components import containers

# ─────────────────────────────────────────────────────────────────
#  Landmark index constants  (MediaPipe 33-point body keypoints)
#  Reference: https://developers.google.com/mediapipe/solutions/
#             vision/pose_landmarker#pose_landmarker_model
# ─────────────────────────────────────────────────────────────────
NOSE            = 0
LEFT_SHOULDER   = 11;  RIGHT_SHOULDER  = 12
LEFT_ELBOW      = 13;  RIGHT_ELBOW     = 14
LEFT_WRIST      = 15;  RIGHT_WRIST     = 16
LEFT_HIP        = 23;  RIGHT_HIP       = 24
LEFT_KNEE       = 25;  RIGHT_KNEE      = 26
LEFT_ANKLE      = 27;  RIGHT_ANKLE     = 28

# MediaPipe skeleton connections (pairs of indices to draw lines between)
CONNECTIONS = [
    (11,12),(11,13),(13,15),(12,14),(14,16),   # arms
    (11,23),(12,24),(23,24),                    # torso
    (23,25),(25,27),(24,26),(26,28),            # legs
    (0,11),(0,12),                              # head-shoulder
]


# ─────────────────────────────────────────────
#  Geometry helpers
# ─────────────────────────────────────────────
def get_xy(landmarks, idx):
    """Return (x, y) as numpy array; landmarks are NormLandmark objects."""
    lm = landmarks[idx]
    return np.array([lm.x, lm.y])


def angle_between(a, b, c):
    """
    Angle in degrees at joint B, formed by the rays B->A and B->C.
    This is the core computation behind all rule-based activity detection.
    """
    ba = a - b
    bc = c - b
    denom = np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9
    cos_a = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def vis(landmarks, idx, threshold=0.5):
    """Check if a single landmark is visible above threshold."""
    return landmarks[idx].visibility is None or landmarks[idx].visibility > threshold


def vis_all(landmarks, *indices, threshold=0.5):
    """Check all landmarks are visible."""
    return all(vis(landmarks, i, threshold) for i in indices)


# ─────────────────────────────────────────────
#  Feature extraction
# ─────────────────────────────────────────────
def extract_angles(lms):
    """
    Compute joint angles from 33 MediaPipe landmarks.
    Returns dict: angle_name -> degrees
    Only computes angles where all three joints are visible.
    """
    angles = {}

    if vis_all(lms, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST):
        angles["left_elbow"] = angle_between(
            get_xy(lms, LEFT_SHOULDER), get_xy(lms, LEFT_ELBOW), get_xy(lms, LEFT_WRIST))

    if vis_all(lms, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST):
        angles["right_elbow"] = angle_between(
            get_xy(lms, RIGHT_SHOULDER), get_xy(lms, RIGHT_ELBOW), get_xy(lms, RIGHT_WRIST))

    if vis_all(lms, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE):
        angles["left_knee"] = angle_between(
            get_xy(lms, LEFT_HIP), get_xy(lms, LEFT_KNEE), get_xy(lms, LEFT_ANKLE))

    if vis_all(lms, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE):
        angles["right_knee"] = angle_between(
            get_xy(lms, RIGHT_HIP), get_xy(lms, RIGHT_KNEE), get_xy(lms, RIGHT_ANKLE))

    if vis_all(lms, LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE):
        angles["left_hip"] = angle_between(
            get_xy(lms, LEFT_SHOULDER), get_xy(lms, LEFT_HIP), get_xy(lms, LEFT_KNEE))

    if vis_all(lms, RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE):
        angles["right_hip"] = angle_between(
            get_xy(lms, RIGHT_SHOULDER), get_xy(lms, RIGHT_HIP), get_xy(lms, RIGHT_KNEE))

    if vis_all(lms, LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW):
        angles["left_shoulder_raise"] = angle_between(
            get_xy(lms, LEFT_HIP), get_xy(lms, LEFT_SHOULDER), get_xy(lms, LEFT_ELBOW))

    return angles


def extract_positions(lms):
    """
    Extract normalised y-coordinates of key body parts.
    Note: In MediaPipe normalised coords, y=0 = top of frame, y=1 = bottom.
    So LARGER y = LOWER in the image = closer to the ground.
    """
    pos = {}

    if vis_all(lms, LEFT_HIP, RIGHT_HIP):
        pos["hip_y"] = (lms[LEFT_HIP].y + lms[RIGHT_HIP].y) / 2
    if vis_all(lms, LEFT_SHOULDER, RIGHT_SHOULDER):
        pos["shoulder_y"] = (lms[LEFT_SHOULDER].y + lms[RIGHT_SHOULDER].y) / 2
    if vis_all(lms, LEFT_KNEE, RIGHT_KNEE, threshold=0.3):
        pos["knee_y"] = (lms[LEFT_KNEE].y + lms[RIGHT_KNEE].y) / 2
    if vis_all(lms, LEFT_ANKLE, RIGHT_ANKLE, threshold=0.3):
        pos["ankle_y"] = (lms[LEFT_ANKLE].y + lms[RIGHT_ANKLE].y) / 2
    if vis(lms, NOSE):
        pos["nose_y"] = lms[NOSE].y
    if vis(lms, LEFT_WRIST):
        pos["left_wrist_y"] = lms[LEFT_WRIST].y
    if vis(lms, RIGHT_WRIST):
        pos["right_wrist_y"] = lms[RIGHT_WRIST].y

    return pos


# ─────────────────────────────────────────────
#  Rule-based activity classifier
# ─────────────────────────────────────────────
def classify_activity(angles, pos):
    """
    Classify human activity from joint angles + body positions.
    Rules are checked from most-specific to most-general.

    Returns: (label: str, hex_color: str)

    HOW THE RULES WORK:
    - joint angles tell us how limbs are bent
    - y-positions tell us the body's vertical layout in frame
    - combining both gives surprisingly robust activity detection
    """

    avg_knee = None
    if "left_knee" in angles and "right_knee" in angles:
        avg_knee = (angles["left_knee"] + angles["right_knee"]) / 2
    elif "left_knee" in angles:
        avg_knee = angles["left_knee"]
    elif "right_knee" in angles:
        avg_knee = angles["right_knee"]

    avg_hip = None
    if "left_hip" in angles and "right_hip" in angles:
        avg_hip = (angles["left_hip"] + angles["right_hip"]) / 2

    avg_elbow = None
    if "left_elbow" in angles and "right_elbow" in angles:
        avg_elbow = (angles["left_elbow"] + angles["right_elbow"]) / 2

    # ── 1. LYING DOWN ────────────────────────────────────────────
    # Body parts are at similar y-levels → horizontal body
    if all(k in pos for k in ["shoulder_y", "hip_y", "knee_y"]):
        y_vals = [pos["shoulder_y"], pos["hip_y"], pos["knee_y"]]
        if max(y_vals) - min(y_vals) < 0.15:
            return "Lying down", "#FF6B6B"

    # ── 2. BOTH HANDS RAISED ─────────────────────────────────────
    if all(k in pos for k in ["left_wrist_y", "right_wrist_y", "shoulder_y"]):
        if (pos["left_wrist_y"] < pos["shoulder_y"] - 0.05 and
                pos["right_wrist_y"] < pos["shoulder_y"] - 0.05):
            return "Hands raised", "#FFD93D"

    # ── 3. ONE HAND RAISED ───────────────────────────────────────
    if "shoulder_y" in pos:
        if "left_wrist_y" in pos and pos["left_wrist_y"] < pos["shoulder_y"] - 0.08:
            return "Left hand raised", "#FFD93D"
        if "right_wrist_y" in pos and pos["right_wrist_y"] < pos["shoulder_y"] - 0.08:
            return "Right hand raised", "#FFD93D"

    # ── 4. SITTING ───────────────────────────────────────────────
    # Knees at ~90° AND hip and knee at similar y-height
    if avg_knee is not None and 60 < avg_knee < 120:
        if "hip_y" in pos and "knee_y" in pos:
            if abs(pos["hip_y"] - pos["knee_y"]) < 0.12:
                return "Sitting", "#A8E6CF"

    # ── 5. SQUATTING ─────────────────────────────────────────────────────
    # Knees bent (<145°) AND torso is vertically compressed (hips close to shoulders)
    if avg_knee is not None and avg_knee < 145:
        if "hip_y" in pos and "shoulder_y" in pos:
            torso_height = pos["hip_y"] - pos["shoulder_y"]
            if torso_height < 0.28:
                return "Squatting", "#4ECDC4"

    # ── 6. BENDING FORWARD ───────────────────────────────────────
    # Hip angle very acute → torso folded toward legs
    if avg_hip is not None and avg_hip < 70:
        return "Bending forward", "#F7DC6F"
    # Shoulder is very close to hip in y-space = bending forward (torso compressed)
    if "shoulder_y" in pos and "hip_y" in pos:
        torso_height = pos["hip_y"] - pos["shoulder_y"]
        if torso_height < 0.15 and (avg_knee is None or avg_knee > 140):
            return "Bending forward", "#F7DC6F"
    # Nose near or below hip level = head dropped = bending far forward
    if "nose_y" in pos and "hip_y" in pos:
        if pos["nose_y"] >= pos["hip_y"] - 0.03:
            if avg_knee is None or avg_knee > 140:
                return "Bending forward", "#F7DC6F"

    # ── 7. ARMS EXTENDED ─────────────────────────────────────────
    # Elbows nearly straight AND shoulders raised out to sides
    if avg_elbow is not None and avg_elbow > 155:
        if "left_shoulder_raise" in angles and angles["left_shoulder_raise"] > 65:
            return "Arms extended (T-pose)", "#BB8FCE"

    # ── 8. STANDING ──────────────────────────────────────────────
    # Knees straight, hip straight → standing
    if avg_knee is not None and avg_knee > 155:
        if avg_hip is not None and avg_hip > 150:
            return "Standing upright", "#85C1E9"
        return "Standing", "#85C1E9"

    # ── 9. PARTIAL / FALLBACK ────────────────────────────────────
    if "shoulder_y" in pos and avg_knee is None:
        return "Upper body visible", "#BDC3C7"

    return "Detecting...", "#BDC3C7"


# ─────────────────────────────────────────────
#  Smoother: prevent label flicker
# ─────────────────────────────────────────────
class ActivitySmoother:
    def __init__(self, window=12):
        self.history = deque(maxlen=window)
        self.current = ("Detecting...", "#BDC3C7")

    def update(self, activity, color):
        self.history.append((activity, color))
        if len(self.history) >= 3:
            labels = [a for a, _ in self.history]
            best_label = Counter(labels).most_common(1)[0][0]
            # Find matching color
            for a, c in self.history:
                if a == best_label:
                    self.current = (best_label, c)
                    break
        else:
            self.current = (activity, color)
        return self.current


# ─────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────
def hex_to_bgr(hex_color):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def draw_skeleton(frame, landmarks, img_w, img_h):
    """Draw skeleton lines and joint circles manually from landmark list."""
    pts = {}
    for idx, lm in enumerate(landmarks):
        pts[idx] = (int(lm.x * img_w), int(lm.y * img_h))

    # Connections
    for i, j in CONNECTIONS:
        if i in pts and j in pts:
            if landmarks[i].visibility > 0.4 and landmarks[j].visibility > 0.4:
                cv2.line(frame, pts[i], pts[j], (255, 255, 255), 2, cv2.LINE_AA)

    # Joints
    key_joints = [NOSE, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW,
                  LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP,
                  LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE]
    for idx in key_joints:
        if landmarks[idx].visibility > 0.4:
            cv2.circle(frame, pts[idx], 5, (0, 200, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pts[idx], 5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_angle_badges(frame, landmarks, angles, img_w, img_h):
    """Show joint angle values as small badges next to relevant joints."""
    joint_map = {
        "left_knee": LEFT_KNEE, "right_knee": RIGHT_KNEE,
        "left_elbow": LEFT_ELBOW, "right_elbow": RIGHT_ELBOW,
        "left_hip": LEFT_HIP,
    }
    for name, idx in joint_map.items():
        if name not in angles:
            continue
        deg = angles[name]
        lm = landmarks[idx]
        if lm.visibility < 0.5:
            continue
        cx, cy = int(lm.x * img_w), int(lm.y * img_h)
        label = f"{deg:.0f}°"
        color = (80, 220, 80) if deg > 150 else (50, 200, 220) if deg > 100 else (60, 100, 230)
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        px, py = cx + 8, cy - 8
        cv2.rectangle(frame, (px-2, py-lh-2), (px+lw+2, py+3), (20, 20, 20), -1)
        cv2.putText(frame, label, (px, py), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)


def draw_activity_label(frame, activity, color_hex):
    bgr = hex_to_bgr(color_hex)
    cv2.rectangle(frame, (10, 10), (360, 55), (30, 30, 30), -1)
    cv2.rectangle(frame, (10, 10), (360, 55), bgr, 2)
    cv2.circle(frame, (30, 33), 8, bgr, -1)
    cv2.putText(frame, activity, (48, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


def draw_hud(frame, fps, visible_count):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Landmarks: {visible_count}/33", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)


def draw_legend(frame):
    h = frame.shape[0]
    items = [
        ("Standing",         "#85C1E9"),
        ("Sitting",          "#A8E6CF"),
        ("Squatting",        "#4ECDC4"),
        ("Bending forward",  "#F7DC6F"),
        ("Hands raised",     "#FFD93D"),
        ("Lying down",       "#FF6B6B"),
    ]
    for i, (label, col) in enumerate(items):
        y = h - 14 - i * 18
        cv2.circle(frame, (18, y), 5, hex_to_bgr(col), -1)
        cv2.putText(frame, label, (28, y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (190, 190, 190), 1, cv2.LINE_AA)


# ─────────────────────────────────────────────
#  Main loop
# ─────────────────────────────────────────────
def run(source, model_path="pose_landmarker.task"):
    if not os.path.exists(model_path):
        print(f"""
[ERROR] Model file not found: {model_path}

Please download the MediaPipe pose landmarker model:
  1. Go to https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
  2. Download 'Pose landmarker (lite)' — the .task file
  3. Save it next to this script as: pose_landmarker.task

Then re-run:  python har_mediapipe.py
""")
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        return

    # Configure the Tasks API pose landmarker
    base_opts = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.PoseLandmarkerOptions(
        base_options=base_opts,
        output_segmentation_masks=False,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    smoother  = ActivitySmoother(window=12)
    prev_time = time.time()
    frame_idx = 0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        print("[INFO] Running. Press Q to quit.")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[INFO] End of stream.")
                break

            h, w = frame.shape[:2]
            frame_idx += 1
            ts_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))

            # Convert to MediaPipe Image
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            result = landmarker.detect_for_video(mp_image, ts_ms)

            if result.pose_landmarks:
                lms = result.pose_landmarks[0]  # first (only) person

                # Draw skeleton
                draw_skeleton(frame, lms, w, h)

                # Extract features
                angles = extract_angles(lms)
                pos    = extract_positions(lms)

                # Classify
                raw_label, raw_color = classify_activity(angles, pos)
                activity, color      = smoother.update(raw_label, raw_color)

                # Angle overlays
                draw_angle_badges(frame, lms, angles, w, h)

                # Visible landmark count
                visible = sum(1 for lm in lms if lm.visibility > 0.5)
                draw_hud(frame, 1.0 / (time.time() - prev_time + 1e-9), visible)
            else:
                activity, color = "No person detected", "#BDC3C7"
                draw_hud(frame, 1.0 / (time.time() - prev_time + 1e-9), 0)

            prev_time = time.time()
            draw_activity_label(frame, activity, color)
            draw_legend(frame)

            cv2.imshow("Skeleton HAR — press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("[INFO] Quit by user.")
                break

    cap.release()
    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="MediaPipe Skeleton Detection + Rule-based Activity Recognition"
    )
    parser.add_argument("--source", default=0,
        help="Webcam index (0,1,2) or path to a video file (default: 0)")
    parser.add_argument("--model", default="pose_landmarker.task",
        help="Path to the MediaPipe pose landmarker .task file")
    args = parser.parse_args()

    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    run(source, model_path=args.model)
