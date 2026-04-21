import os
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.components.containers.landmark import NormalizedLandmark


# -----------------------------
# User configuration
# -----------------------------
SIGN_NAME = "Good_evening"  # Change this manually before running.
TARGET_ACCEPTED_SAMPLES = 30
SEQUENCE_LENGTH = 30
DATA_PATH = "MP_Data"
CAMERA_INDEX = 0
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Path to the downloaded holistic model
MODEL_PATH = "holistic_landmarker.task"

# Optional preprocessing. Keep False for best MediaPipe landmark quality.
APPLY_GRAYSCALE_PREPROCESS = False

# Keep inference unflipped for correct left/right handedness.
MIRROR_PREVIEW = True
GET_READY_SECONDS = 3.0
SEQUENCE_DURATION_SECONDS = 3         # total seconds per sample

# Derived: interval between frames so 30 frames fill exactly 4 seconds
FRAME_INTERVAL_S = SEQUENCE_DURATION_SECONDS / SEQUENCE_LENGTH   # ~0.133 s


POSE_FEATURES = 33 * 4   # x, y, z, visibility
HAND_FEATURES = 21 * 3   # x, y, z
FEATURE_DIM = POSE_FEATURES + HAND_FEATURES + HAND_FEATURES  # 258


# -----------------------------------------------------------------------
# Drawing helpers (Tasks API drawing)
# -----------------------------------------------------------------------
_mp_drawing = mp.solutions.drawing_utils if hasattr(mp, "solutions") else None

# We'll draw manually since mp.solutions may not be available
POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,7),(0,4),(4,5),(5,6),(6,8),
    (9,10),(11,12),(11,13),(13,15),(15,17),(15,19),(15,21),
    (17,19),(12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    (11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28),
    (27,29),(28,30),(29,31),(30,32),(27,31),(28,32),
]
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Apply lightweight preprocessing before MediaPipe inference."""
    processed = cv2.GaussianBlur(frame, (3, 3), 0)
    if APPLY_GRAYSCALE_PREPROCESS:
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        processed = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return processed


def _draw_connections(image, landmarks, connections, color, thickness=2):
    h, w = image.shape[:2]
    for a, b in connections:
        if a < len(landmarks) and b < len(landmarks):
            pt1 = (int(landmarks[a].x * w), int(landmarks[a].y * h))
            pt2 = (int(landmarks[b].x * w), int(landmarks[b].y * h))
            cv2.line(image, pt1, pt2, color, thickness)


def _draw_points(image, landmarks, color, radius=3):
    h, w = image.shape[:2]
    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), radius, color, -1)


def draw_holistic_landmarks(image: np.ndarray, result: mp_vision.HolisticLandmarkerResult) -> None:
    """Draw pose and hand landmarks from Tasks API result."""
    if result.pose_landmarks:
        _draw_connections(image, result.pose_landmarks, POSE_CONNECTIONS, (80, 44, 121))
        _draw_points(image, result.pose_landmarks, (80, 22, 10))

    if result.left_hand_landmarks:
        _draw_connections(image, result.left_hand_landmarks, HAND_CONNECTIONS, (121, 44, 250))
        _draw_points(image, result.left_hand_landmarks, (121, 22, 76))

    if result.right_hand_landmarks:
        _draw_connections(image, result.right_hand_landmarks, HAND_CONNECTIONS, (245, 66, 230))
        _draw_points(image, result.right_hand_landmarks, (245, 117, 66))


def extract_pose_hands_keypoints(result: mp_vision.HolisticLandmarkerResult) -> np.ndarray:
    """Return a fixed-size keypoint vector: pose(132) + left_hand(63) + right_hand(63) = 258."""
    if result.pose_landmarks:
        pose = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility or 0.0] for lm in result.pose_landmarks],
            dtype=np.float32,
        ).flatten()
    else:
        pose = np.zeros(POSE_FEATURES, dtype=np.float32)

    if result.left_hand_landmarks:
        left_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in result.left_hand_landmarks],
            dtype=np.float32,
        ).flatten()
    else:
        left_hand = np.zeros(HAND_FEATURES, dtype=np.float32)

    if result.right_hand_landmarks:
        right_hand = np.array(
            [[lm.x, lm.y, lm.z] for lm in result.right_hand_landmarks],
            dtype=np.float32,
        ).flatten()
    else:
        right_hand = np.zeros(HAND_FEATURES, dtype=np.float32)

    keypoints = np.concatenate([pose, left_hand, right_hand]).astype(np.float32)
    if keypoints.shape[0] != FEATURE_DIM:
        raise ValueError(f"Expected feature length {FEATURE_DIM}, got {keypoints.shape[0]}")
    return keypoints


def get_next_sequence_id(action_dir: Path) -> int:
    numeric_dirs = [int(p.name) for p in action_dir.iterdir() if p.is_dir() and p.name.isdigit()]
    return max(numeric_dirs) + 1 if numeric_dirs else 0


def save_sample(sample_buffer, action_dir: Path, sequence_id: int) -> Path:
    """Save one accepted sample of 30 frames to disk."""
    sequence_dir = action_dir / str(sequence_id)
    sequence_dir.mkdir(parents=True, exist_ok=False)
    for frame_idx, keypoints in enumerate(sample_buffer):
        np.save(sequence_dir / f"{frame_idx}.npy", keypoints)
    return sequence_dir


def overlay_status(image: np.ndarray, sign_name: str, accepted: int, frame_idx: int, mode: str) -> np.ndarray:
    display = image.copy()
    h, w = display.shape[:2]
    cv2.rectangle(display, (0, 0), (w, 90), (20, 20, 20), -1)
    cv2.putText(display, f"Sign: {sign_name}", (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(
        display,
        f"Accepted: {accepted}/{TARGET_ACCEPTED_SAMPLES}",
        (12, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    cv2.putText(
        display,
        f"Frame: {frame_idx}/{SEQUENCE_LENGTH} | Mode: {mode}",
        (12, 79),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 255, 180),
        2,
    )
    return display


def show_review_prompt(last_frame: np.ndarray, accepted: int) -> None:
    review = last_frame.copy()
    h, w = review.shape[:2]
    cv2.rectangle(review, (0, h - 90), (w, h), (0, 0, 0), -1)
    cv2.putText(
        review,
        f"Sample {accepted + 1}: Press Y to save, N to retake, Q to quit",
        (12, h - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.imshow("Pose+Hands Data Collector", review)


def main() -> None:
    sign_name = SIGN_NAME.strip()
    if not sign_name:
        raise ValueError("SIGN_NAME cannot be empty. Set SIGN_NAME to the sign label you want to collect.")

    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model file '{MODEL_PATH}' not found.\n"
            "Download it with:\n"
            "  Invoke-WebRequest -Uri 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task' -OutFile holistic_landmarker.task"
        )

    action_dir = Path(DATA_PATH) / sign_name
    action_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Pose+Hands Data Collector  (MediaPipe Tasks API)")
    print(f"Sign name          : {sign_name}")
    print(f"Target samples     : {TARGET_ACCEPTED_SAMPLES}")
    print(f"Frames per sample  : {SEQUENCE_LENGTH}")
    print(f"Feature length     : {FEATURE_DIM}")
    print(f"Output dir         : {action_dir.resolve()}")
    print("Controls: Q = quit, Y = save sample, N = retake sample")
    print("=" * 60)

    # Build HolisticLandmarker in VIDEO mode (synchronous, per-frame timestamps)
    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.HolisticLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        min_face_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_pose_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_hand_landmarks_confidence=MIN_TRACKING_CONFIDENCE,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}")

    accepted_samples = 0
    should_quit = False
    start_time = time.time()

    def get_timestamp_ms() -> int:
        return int((time.time() - start_time) * 1000)

    with mp_vision.HolisticLandmarker.create_from_options(options) as landmarker:

        def process_frame(frame):
            """Run holistic detection and return (annotated_image, result)."""
            processed = preprocess_frame(frame)
            rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = get_timestamp_ms()
            result = landmarker.detect_for_video(mp_image, ts)
            annotated = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            draw_holistic_landmarks(annotated, result)
            return annotated, result

        # ---- Countdown ----
        def show_countdown(accepted: int) -> bool:
            """Returns True if user quit."""
            deadline = time.time() + GET_READY_SECONDS
            while time.time() < deadline:
                ret, frame = cap.read()
                if not ret:
                    continue
                annotated, _ = process_frame(frame)
                display_frame = cv2.flip(annotated, 1) if MIRROR_PREVIEW else annotated
                display = overlay_status(display_frame, sign_name, accepted, 0, "GET READY")
                h, w = display.shape[:2]
                remaining = deadline - time.time()
                cv2.rectangle(display, (0, h - 90), (w, h), (0, 0, 0), -1)
                cv2.putText(
                    display,
                    f"Starting in {remaining:.1f}s",
                    (12, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 255),
                    2,
                )
                cv2.imshow("Pose+Hands Data Collector", display)
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    return True
            return False

        while accepted_samples < TARGET_ACCEPTED_SAMPLES and not should_quit:
            should_quit = show_countdown(accepted_samples)
            if should_quit:
                break

            sample_buffer = []
            frame_idx = 0
            last_display = None
            next_frame_time = time.time()   # schedule first frame immediately

            while frame_idx < SEQUENCE_LENGTH:
                # Wait until the next scheduled capture time
                now = time.time()
                wait_s = next_frame_time - now
                if wait_s > 0:
                    # Poll for 'q' while waiting; use 10 ms slices
                    slices = int(wait_s * 1000 / 10)
                    for _ in range(slices):
                        if cv2.waitKey(10) & 0xFF == ord("q"):
                            should_quit = True
                            break
                        if last_display is not None:
                            cv2.imshow("Pose+Hands Data Collector", last_display)
                    if should_quit:
                        break

                next_frame_time += FRAME_INTERVAL_S  # advance schedule

                ret, frame = cap.read()
                if not ret:
                    print("Frame read failed. Trying next frame...")
                    continue

                annotated, result = process_frame(frame)
                keypoints = extract_pose_hands_keypoints(result)
                sample_buffer.append(keypoints)
                frame_idx += 1

                display_frame = cv2.flip(annotated, 1) if MIRROR_PREVIEW else annotated
                elapsed_pct = frame_idx / SEQUENCE_LENGTH
                mode_label = f"CAPTURING  {elapsed_pct*100:.0f}%  ({SEQUENCE_DURATION_SECONDS:.0f}s)"
                display = overlay_status(display_frame, sign_name, accepted_samples, frame_idx, mode_label)
                last_display = display
                cv2.imshow("Pose+Hands Data Collector", display)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    should_quit = True
                    break

            if should_quit:
                break

            if len(sample_buffer) != SEQUENCE_LENGTH:
                print("Sample capture interrupted. Retrying sample...")
                continue

            # Review prompt
            while True:
                show_review_prompt(last_display, accepted_samples)
                key = cv2.waitKey(0) & 0xFF
                if key == ord("y"):
                    sequence_id = get_next_sequence_id(action_dir)
                    saved_dir = save_sample(sample_buffer, action_dir, sequence_id)
                    accepted_samples += 1
                    print(f"Saved sample {accepted_samples}/{TARGET_ACCEPTED_SAMPLES} at: {saved_dir}")
                    break
                if key == ord("n"):
                    print(f"Retaking sample {accepted_samples + 1}...")
                    break
                if key == ord("q"):
                    should_quit = True
                    break

            if should_quit:
                break

    cap.release()
    cv2.destroyAllWindows()

    print("=" * 60)
    print("Collection ended.")
    print(f"Accepted samples saved: {accepted_samples}")
    print(f"Output location: {action_dir.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
