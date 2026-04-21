import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


POSE_DIM = 33 * 4
LEFT_HAND_DIM = 21 * 3
RIGHT_HAND_DIM = 21 * 3
FEATURE_DIM = POSE_DIM + LEFT_HAND_DIM + RIGHT_HAND_DIM  # 258
SEQUENCE_LENGTH = 30

POSE_SLICE = slice(0, 132)
LEFT_HAND_SLICE = slice(132, 195)
RIGHT_HAND_SLICE = slice(195, 258)

# Legacy layout with face included: pose(132) + face(1404) + lh(63) + rh(63) = 1662
LEGACY_FACE_FEATURE_DIM = 1662
LEGACY_LEFT_HAND_SLICE = slice(1536, 1599)
LEGACY_RIGHT_HAND_SLICE = slice(1599, 1662)

POSE_VISIBILITY_INDICES = np.arange(3, 132, 4)
POSE_X_INDICES = np.arange(0, 132, 4)
LEFT_HAND_X_INDICES = np.arange(132, 195, 3)
RIGHT_HAND_X_INDICES = np.arange(195, 258, 3)
HAND_INDICES = np.arange(132, 258)
NON_VISIBILITY_INDICES = np.setdiff1d(np.arange(258), POSE_VISIBILITY_INDICES)

AUGMENTATION_ORDER = [
    "original",
    "gaussian_noise",
    "horizontal_flip",
    "time_warp_slow",
    "time_warp_fast",
    "temporal_shift",
    "spatial_scale",
    "hand_jitter",
    "flip_plus_noise",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sign Language dataset preprocessing and augmentation pipeline")
    parser.add_argument("--data-path", default="MP_Data", help="Path to raw frame-level dataset")
    parser.add_argument("--output-path", default="Processed_Data", help="Path to save processed sequence-level dataset")
    parser.add_argument("--expected-sign-count", type=int, default=10, help="Expected number of sign folders")
    parser.add_argument(
        "--expected-sequences-per-sign",
        type=int,
        default=None,
        help="Optional exact sequence count expected for every sign",
    )
    parser.add_argument("--sequence-length", type=int, default=SEQUENCE_LENGTH, help="Frames per sequence")
    parser.add_argument("--feature-dim", type=int, default=FEATURE_DIM, help="Expected per-frame feature dimension")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--allow-legacy-1662",
        action="store_true",
        help="Allow legacy 1662-dim raw frames and convert to 258 by dropping face",
    )
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="Delete output path if it already exists",
    )
    return parser.parse_args()


def extract_pose_hands_from_legacy(frame: np.ndarray) -> np.ndarray:
    if frame.shape != (LEGACY_FACE_FEATURE_DIM,):
        raise ValueError(f"Expected legacy frame shape ({LEGACY_FACE_FEATURE_DIM},), got {frame.shape}")

    pose = frame[POSE_SLICE]
    left_hand = frame[LEGACY_LEFT_HAND_SLICE]
    right_hand = frame[LEGACY_RIGHT_HAND_SLICE]
    return np.concatenate([pose, left_hand, right_hand]).astype(np.float64)


def load_frame_as_258(frame_path: Path, allow_legacy_1662: bool, expected_feature_dim: int) -> Tuple[np.ndarray, Tuple[int, ...]]:
    arr = np.load(frame_path)
    raw_shape = tuple(arr.shape)

    if arr.shape == (expected_feature_dim,):
        return arr.astype(np.float64), raw_shape

    if allow_legacy_1662 and arr.shape == (LEGACY_FACE_FEATURE_DIM,):
        return extract_pose_hands_from_legacy(arr), raw_shape

    raise ValueError(
        f"Unexpected frame shape at {frame_path}: {arr.shape}. "
        f"Expected ({expected_feature_dim},)"
        + (f" or ({LEGACY_FACE_FEATURE_DIM},) with --allow-legacy-1662" if allow_legacy_1662 else "")
    )


def sorted_numeric_dirs(path: Path) -> List[Path]:
    return sorted([p for p in path.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))


def audit_raw_data(
    data_path: Path,
    expected_sign_count: int,
    expected_sequences_per_sign: int,
    sequence_length: int,
    expected_feature_dim: int,
    allow_legacy_1662: bool,
) -> Dict:
    if not data_path.exists():
        raise FileNotFoundError(f"Raw data folder not found: {data_path}")

    sign_dirs = sorted([p for p in data_path.iterdir() if p.is_dir()], key=lambda p: p.name.lower())

    summary = {
        "feature_structure_confirmation": {
            "expected": {
                "pose": 132,
                "left_hand": 63,
                "right_hand": 63,
                "total": expected_feature_dim,
                "sequence_shape": [sequence_length, expected_feature_dim],
            },
            "confirmed": False,
        },
        "sign_count": len(sign_dirs),
        "sign_names": [p.name for p in sign_dirs],
        "per_sign": {},
        "global_anomalies": [],
        "global_warnings": [],
        "raw_shape_set": [],
    }

    all_raw_shapes = set()
    per_sign_sequence_counts = []

    for sign_dir in sign_dirs:
        sign_name = sign_dir.name
        sequence_dirs = sorted_numeric_dirs(sign_dir)
        per_sign_sequence_counts.append(len(sequence_dirs))

        sign_stats = {
            "sequence_count": len(sequence_dirs),
            "frame_count_distribution": {},
            "bad_frame_count_sequences": [],
            "sample_shape": None,
            "all_zero_frames": 0,
            "nan_frames": 0,
            "inf_frames": 0,
            "min_value": None,
            "max_value": None,
            "missing_pose_frames": 0,
            "missing_left_hand_frames": 0,
            "missing_right_hand_frames": 0,
            "missing_both_hands_frames": 0,
            "total_frames": 0,
            "seq_left_missing_ratios": [],
            "seq_right_missing_ratios": [],
            "sequence_ids": [int(p.name) for p in sequence_dirs],
            "sample_frame_path": None,
        }

        sign_min = None
        sign_max = None

        for seq_dir in sequence_dirs:
            frame_files = [p for p in seq_dir.glob("*.npy") if p.stem.isdigit()]
            frame_stems = sorted([int(p.stem) for p in frame_files])
            frame_count = len(frame_files)
            seq_left_missing = 0
            seq_right_missing = 0
            seq_valid_frames = 0

            sign_stats["frame_count_distribution"][str(frame_count)] = (
                sign_stats["frame_count_distribution"].get(str(frame_count), 0) + 1
            )

            expected_stems = list(range(sequence_length))
            if frame_count != sequence_length or frame_stems != expected_stems:
                sign_stats["bad_frame_count_sequences"].append(int(seq_dir.name))

            for frame_num in expected_stems:
                frame_path = seq_dir / f"{frame_num}.npy"
                if not frame_path.exists():
                    continue

                frame_258, raw_shape = load_frame_as_258(frame_path, allow_legacy_1662, expected_feature_dim)
                all_raw_shapes.add(raw_shape)

                if sign_stats["sample_shape"] is None:
                    sign_stats["sample_shape"] = list(frame_258.shape)
                    sign_stats["sample_frame_path"] = str(frame_path)

                sign_stats["total_frames"] += 1
                seq_valid_frames += 1

                if np.all(frame_258 == 0):
                    sign_stats["all_zero_frames"] += 1
                if np.isnan(frame_258).any():
                    sign_stats["nan_frames"] += 1
                if np.isinf(frame_258).any():
                    sign_stats["inf_frames"] += 1

                fmin = float(np.nanmin(frame_258))
                fmax = float(np.nanmax(frame_258))
                sign_min = fmin if sign_min is None else min(sign_min, fmin)
                sign_max = fmax if sign_max is None else max(sign_max, fmax)

                pose_block = frame_258[POSE_SLICE]
                left_hand_block = frame_258[LEFT_HAND_SLICE]
                right_hand_block = frame_258[RIGHT_HAND_SLICE]

                if np.all(pose_block == 0):
                    sign_stats["missing_pose_frames"] += 1
                if np.all(left_hand_block == 0):
                    sign_stats["missing_left_hand_frames"] += 1
                    seq_left_missing += 1
                if np.all(right_hand_block == 0):
                    sign_stats["missing_right_hand_frames"] += 1
                    seq_right_missing += 1
                if np.all(left_hand_block == 0) and np.all(right_hand_block == 0):
                    sign_stats["missing_both_hands_frames"] += 1

            if seq_valid_frames > 0:
                sign_stats["seq_left_missing_ratios"].append(seq_left_missing / seq_valid_frames)
                sign_stats["seq_right_missing_ratios"].append(seq_right_missing / seq_valid_frames)

        sign_stats["min_value"] = sign_min
        sign_stats["max_value"] = sign_max
        summary["per_sign"][sign_name] = sign_stats

    summary["raw_shape_set"] = sorted([list(s) for s in all_raw_shapes])

    # Global checks required before proceeding.
    if len(sign_dirs) != expected_sign_count:
        summary["global_anomalies"].append(
            f"Expected {expected_sign_count} sign folders, found {len(sign_dirs)}"
        )

    if per_sign_sequence_counts and len(set(per_sign_sequence_counts)) != 1:
        summary["global_anomalies"].append(
            f"Inconsistent sequence counts across signs: {per_sign_sequence_counts}"
        )

    if expected_sequences_per_sign is not None:
        bad = [c for c in per_sign_sequence_counts if c != expected_sequences_per_sign]
        if bad:
            summary["global_anomalies"].append(
                f"Expected {expected_sequences_per_sign} sequences per sign, got: {per_sign_sequence_counts}"
            )

    for sign_name, stats in summary["per_sign"].items():
        if stats["bad_frame_count_sequences"]:
            summary["global_anomalies"].append(
                f"Sign '{sign_name}' has sequences without exactly {sequence_length} frames: {stats['bad_frame_count_sequences'][:5]}"
            )

        if stats["sample_shape"] != [expected_feature_dim]:
            summary["global_anomalies"].append(
                f"Sign '{sign_name}' sample frame shape is {stats['sample_shape']}, expected [{expected_feature_dim}]"
            )

        if stats["nan_frames"] > 0:
            summary["global_anomalies"].append(f"Sign '{sign_name}' has {stats['nan_frames']} frames containing NaN")

        if stats["inf_frames"] > 0:
            summary["global_anomalies"].append(f"Sign '{sign_name}' has {stats['inf_frames']} frames containing Inf")

        # Hard constraint: no sign may be completely missing hand data across all frames.
        total_frames = stats["total_frames"]
        if total_frames > 0 and stats["missing_both_hands_frames"] == total_frames:
            summary["global_anomalies"].append(
                f"Sign '{sign_name}' has no hand data (both hands missing) in all frames"
            )

    # Warning: >50% missing hand frames across most sequences.
    for sign_name, stats in summary["per_sign"].items():
        left_missing_ratios = stats["seq_left_missing_ratios"]
        right_missing_ratios = stats["seq_right_missing_ratios"]

        if left_missing_ratios:
            frac_sequences_bad = np.mean(np.array(left_missing_ratios) > 0.5)
            if frac_sequences_bad > 0.5:
                summary["global_warnings"].append(
                    f"Sign '{sign_name}' left hand missing in >50% frames across most sequences"
                )

        if right_missing_ratios:
            frac_sequences_bad = np.mean(np.array(right_missing_ratios) > 0.5)
            if frac_sequences_bad > 0.5:
                summary["global_warnings"].append(
                    f"Sign '{sign_name}' right hand missing in >50% frames across most sequences"
                )

    # Final confirmation for corrected feature structure.
    structure_ok = len(summary["global_anomalies"]) == 0
    summary["feature_structure_confirmation"]["confirmed"] = bool(structure_ok)

    return summary


def load_all_sequences(
    data_path: Path,
    sign_names: List[str],
    sequence_length: int,
    expected_feature_dim: int,
    allow_legacy_1662: bool,
) -> Dict[str, np.ndarray]:
    loaded = {}

    for sign_name in sign_names:
        sign_dir = data_path / sign_name
        sequence_dirs = sorted_numeric_dirs(sign_dir)
        sequences = []

        for seq_dir in sequence_dirs:
            frames = []
            for frame_num in range(sequence_length):
                frame_path = seq_dir / f"{frame_num}.npy"
                if not frame_path.exists():
                    raise FileNotFoundError(f"Missing frame: {frame_path}")
                frame_258, _ = load_frame_as_258(frame_path, allow_legacy_1662, expected_feature_dim)
                frames.append(frame_258)

            seq_arr = np.stack(frames, axis=0)
            if seq_arr.shape != (sequence_length, expected_feature_dim):
                raise ValueError(
                    f"Sequence shape mismatch at {seq_dir}: {seq_arr.shape}, expected {(sequence_length, expected_feature_dim)}"
                )
            sequences.append(seq_arr)

        loaded[sign_name] = np.stack(sequences, axis=0)

    return loaded


def detect_missing_blocks(sequence: np.ndarray) -> Dict[str, np.ndarray]:
    return {
        "pose_missing": np.all(sequence[:, POSE_SLICE] == 0, axis=1),
        "left_hand_missing": np.all(sequence[:, LEFT_HAND_SLICE] == 0, axis=1),
        "right_hand_missing": np.all(sequence[:, RIGHT_HAND_SLICE] == 0, axis=1),
    }


def interpolate_block(block: np.ndarray, missing_mask: np.ndarray) -> np.ndarray:
    if not missing_mask.any():
        return block
    if missing_mask.all():
        return block

    out = block.copy()
    t = np.arange(block.shape[0], dtype=np.float64)
    valid = ~missing_mask

    for d in range(block.shape[1]):
        out[:, d] = np.interp(t, t[valid], block[valid, d])

    return out


def interpolate_missing_blocks(sequence: np.ndarray) -> np.ndarray:
    out = sequence.copy()

    pose = out[:, POSE_SLICE]
    left_hand = out[:, LEFT_HAND_SLICE]
    right_hand = out[:, RIGHT_HAND_SLICE]

    out[:, POSE_SLICE] = interpolate_block(pose, np.all(pose == 0, axis=1))
    out[:, LEFT_HAND_SLICE] = interpolate_block(left_hand, np.all(left_hand == 0, axis=1))
    out[:, RIGHT_HAND_SLICE] = interpolate_block(right_hand, np.all(right_hand == 0, axis=1))

    return out


def anchor_normalize(sequence: np.ndarray) -> np.ndarray:
    out = sequence.copy()
    t = out.shape[0]

    pose = out[:, POSE_SLICE].reshape(t, 33, 4)
    left_hand = out[:, LEFT_HAND_SLICE].reshape(t, 21, 3)
    right_hand = out[:, RIGHT_HAND_SLICE].reshape(t, 21, 3)

    left_shoulder = pose[:, 11, :2]
    right_shoulder = pose[:, 12, :2]

    anchor = (left_shoulder + right_shoulder) / 2.0
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=1)
    scale = np.where(shoulder_width < 1e-6, 1.0, shoulder_width)

    pose[:, :, :2] = (pose[:, :, :2] - anchor[:, None, :]) / scale[:, None, None]
    left_hand[:, :, :2] = (left_hand[:, :, :2] - anchor[:, None, :]) / scale[:, None, None]
    right_hand[:, :, :2] = (right_hand[:, :, :2] - anchor[:, None, :]) / scale[:, None, None]

    out[:, POSE_SLICE] = pose.reshape(t, POSE_DIM)
    out[:, LEFT_HAND_SLICE] = left_hand.reshape(t, LEFT_HAND_DIM)
    out[:, RIGHT_HAND_SLICE] = right_hand.reshape(t, RIGHT_HAND_DIM)

    return out


def clip_non_visibility(sequence: np.ndarray, clip_min: float = -5.0, clip_max: float = 5.0) -> np.ndarray:
    out = sequence.copy()
    out[:, NON_VISIBILITY_INDICES] = np.clip(out[:, NON_VISIBILITY_INDICES], clip_min, clip_max)
    return out


def temporal_smooth_3frame(sequence: np.ndarray) -> np.ndarray:
    out = sequence.copy()

    if len(sequence) <= 1:
        return out

    out[0] = (sequence[0] + sequence[1]) / 2.0
    out[-1] = (sequence[-2] + sequence[-1]) / 2.0

    if len(sequence) > 2:
        out[1:-1] = (sequence[:-2] + sequence[1:-1] + sequence[2:]) / 3.0

    return out


def preprocess_sequence(sequence: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    missing_info = detect_missing_blocks(sequence)
    step_1 = interpolate_missing_blocks(sequence)
    step_2 = anchor_normalize(step_1)
    step_3 = clip_non_visibility(step_2)
    step_4 = temporal_smooth_3frame(step_3)
    step_5 = step_4.astype(np.float32)
    return step_5, missing_info


def preprocess_all_sequences(dataset_by_sign: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    processed = {}
    missing_stats = {}

    for sign_name, sign_sequences in dataset_by_sign.items():
        cleaned_sequences = []
        seq_left_missing_ratios = []
        seq_right_missing_ratios = []

        for seq in sign_sequences:
            cleaned_seq, missing_info = preprocess_sequence(seq.astype(np.float64))
            cleaned_sequences.append(cleaned_seq)
            seq_left_missing_ratios.append(float(np.mean(missing_info["left_hand_missing"])))
            seq_right_missing_ratios.append(float(np.mean(missing_info["right_hand_missing"])))

        processed[sign_name] = np.stack(cleaned_sequences, axis=0)

        left_major_missing = float(np.mean(np.array(seq_left_missing_ratios) > 0.5)) if seq_left_missing_ratios else 0.0
        right_major_missing = float(np.mean(np.array(seq_right_missing_ratios) > 0.5)) if seq_right_missing_ratios else 0.0

        missing_stats[sign_name] = {
            "avg_left_hand_missing_ratio": float(np.mean(seq_left_missing_ratios)) if seq_left_missing_ratios else 0.0,
            "avg_right_hand_missing_ratio": float(np.mean(seq_right_missing_ratios)) if seq_right_missing_ratios else 0.0,
            "frac_sequences_left_missing_gt_50pct": left_major_missing,
            "frac_sequences_right_missing_gt_50pct": right_major_missing,
            "flag_left_hand_quality_issue": left_major_missing > 0.5,
            "flag_right_hand_quality_issue": right_major_missing > 0.5,
        }

    return processed, missing_stats


def split_train_test(
    processed_by_sign: Dict[str, np.ndarray],
    train_ratio: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    train, test = {}, {}

    for sign_name, sequences in processed_by_sign.items():
        n = sequences.shape[0]
        if n < 2:
            raise ValueError(f"Not enough sequences to split for sign '{sign_name}' (n={n})")

        idx = np.arange(n)
        rng.shuffle(idx)

        train_count = int(np.floor(n * train_ratio))
        if train_count <= 0 or train_count >= n:
            raise ValueError(f"Invalid split for sign '{sign_name}': n={n}, train_count={train_count}")

        train_idx = idx[:train_count]
        test_idx = idx[train_count:]

        train[sign_name] = sequences[train_idx]
        test[sign_name] = sequences[test_idx]

    return train, test


def preserve_visibility(original: np.ndarray, augmented: np.ndarray) -> np.ndarray:
    out = augmented.copy()
    out[:, POSE_VISIBILITY_INDICES] = original[:, POSE_VISIBILITY_INDICES]
    return out


def add_gaussian_noise(sequence: np.ndarray, sigma: float, target_indices: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = sequence.copy()
    noise = rng.normal(loc=0.0, scale=sigma, size=out[:, target_indices].shape)
    out[:, target_indices] += noise
    return out


def horizontal_flip(sequence: np.ndarray) -> np.ndarray:
    out = sequence.copy()
    t = out.shape[0]

    out[:, POSE_X_INDICES] *= -1.0

    left_hand = out[:, LEFT_HAND_SLICE].copy().reshape(t, 21, 3)
    right_hand = out[:, RIGHT_HAND_SLICE].copy().reshape(t, 21, 3)

    left_hand[:, :, 0] *= -1.0
    right_hand[:, :, 0] *= -1.0

    out[:, LEFT_HAND_SLICE] = right_hand.reshape(t, LEFT_HAND_DIM)
    out[:, RIGHT_HAND_SLICE] = left_hand.reshape(t, RIGHT_HAND_DIM)

    return out


def time_warp(sequence: np.ndarray, speed_factor: float) -> np.ndarray:
    if speed_factor <= 0:
        raise ValueError(f"speed_factor must be > 0, got {speed_factor}")

    t = sequence.shape[0]
    if t <= 1:
        return sequence.copy()

    if np.isclose(speed_factor, 1.0):
        return sequence.copy()

    src_t = np.arange(t, dtype=np.float64)
    # Power-law remap keeps endpoints fixed while changing temporal pace.
    src_norm = src_t / (t - 1)
    gamma = 1.0 / float(speed_factor)
    warped_t = np.power(src_norm, gamma) * (t - 1)

    out = np.empty_like(sequence)
    for feature_idx in range(sequence.shape[1]):
        out[:, feature_idx] = np.interp(warped_t, src_t, sequence[:, feature_idx])

    return out


def temporal_shift(sequence: np.ndarray, shift: int) -> np.ndarray:
    if shift == 0:
        return sequence.copy()

    if shift > 0:
        return np.vstack([np.repeat(sequence[:1], shift, axis=0), sequence[:-shift]])

    k = -shift
    return np.vstack([sequence[k:], np.repeat(sequence[-1:], k, axis=0)])


def spatial_scale(sequence: np.ndarray, scale_factor: float) -> np.ndarray:
    out = sequence.copy()
    out[:, NON_VISIBILITY_INDICES] *= scale_factor
    return out


def finalize_augmented_sequence(original: np.ndarray, augmented: np.ndarray) -> np.ndarray:
    out = preserve_visibility(original, augmented)
    out = clip_non_visibility(out)
    return out.astype(np.float32)


def augment_one_sequence(sequence: np.ndarray, rng: np.random.Generator) -> List[np.ndarray]:
    base = sequence.astype(np.float64)

    aug = {}
    aug["original"] = base.copy()
    aug["gaussian_noise"] = add_gaussian_noise(base, sigma=0.02, target_indices=NON_VISIBILITY_INDICES, rng=rng)
    aug["horizontal_flip"] = horizontal_flip(base)
    aug["time_warp_slow"] = time_warp(base, speed_factor=0.85)
    aug["time_warp_fast"] = time_warp(base, speed_factor=1.15)

    shift_val = int(rng.choice([-3, -2, 2, 3]))
    aug["temporal_shift"] = temporal_shift(base, shift=shift_val)

    scale_val = float(rng.uniform(0.85, 1.15))
    aug["spatial_scale"] = spatial_scale(base, scale_factor=scale_val)

    aug["hand_jitter"] = add_gaussian_noise(base, sigma=0.03, target_indices=HAND_INDICES, rng=rng)

    flipped = horizontal_flip(base)
    aug["flip_plus_noise"] = add_gaussian_noise(flipped, sigma=0.015, target_indices=NON_VISIBILITY_INDICES, rng=rng)

    final_sequences = []
    for name in AUGMENTATION_ORDER:
        final_sequences.append(finalize_augmented_sequence(base, aug[name]))

    return final_sequences


def augment_training_data(train_by_sign: Dict[str, np.ndarray], seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    augmented = {}

    for sign_name, sequences in train_by_sign.items():
        aug_sequences = []
        for seq in sequences:
            aug_sequences.extend(augment_one_sequence(seq, rng))
        augmented[sign_name] = np.stack(aug_sequences, axis=0)

    return augmented


def save_processed_data(
    output_path: Path,
    train_by_sign: Dict[str, np.ndarray],
    test_by_sign: Dict[str, np.ndarray],
    metadata: Dict,
    overwrite_output: bool,
) -> None:
    if output_path.exists():
        if not overwrite_output:
            raise FileExistsError(
                f"Output path already exists: {output_path}. Use --overwrite-output to replace it."
            )
        shutil.rmtree(output_path)

    (output_path / "train").mkdir(parents=True, exist_ok=True)
    (output_path / "test").mkdir(parents=True, exist_ok=True)

    for split_name, split_data in [("train", train_by_sign), ("test", test_by_sign)]:
        for sign_name, sequences in split_data.items():
            sign_dir = output_path / split_name / sign_name
            sign_dir.mkdir(parents=True, exist_ok=True)
            for i, seq in enumerate(sequences):
                np.save(sign_dir / f"{i}.npy", seq.astype(np.float32))

    metadata_path = output_path / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def verify_processed_data(
    output_path: Path,
    sign_names: List[str],
    expected_train_counts: Dict[str, int],
    expected_test_counts: Dict[str, int],
) -> List[Dict[str, object]]:
    errors = []
    table_rows = []

    for sign_name in sign_names:
        sign_ok = True
        train_dir = output_path / "train" / sign_name
        test_dir = output_path / "test" / sign_name

        train_files = sorted([p for p in train_dir.glob("*.npy") if p.stem.isdigit()], key=lambda p: int(p.stem))
        test_files = sorted([p for p in test_dir.glob("*.npy") if p.stem.isdigit()], key=lambda p: int(p.stem))

        if len(train_files) != expected_train_counts[sign_name]:
            sign_ok = False
            errors.append(
                f"Train file count mismatch for '{sign_name}': expected {expected_train_counts[sign_name]}, got {len(train_files)}"
            )

        if len(test_files) != expected_test_counts[sign_name]:
            sign_ok = False
            errors.append(
                f"Test file count mismatch for '{sign_name}': expected {expected_test_counts[sign_name]}, got {len(test_files)}"
            )

        for split_name, files in [("train", train_files), ("test", test_files)]:
            for fp in files:
                arr = np.load(fp)

                if arr.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
                    sign_ok = False
                    errors.append(f"Shape mismatch at {fp}: {arr.shape}")
                    continue

                if arr.dtype != np.float32:
                    sign_ok = False
                    errors.append(f"Dtype mismatch at {fp}: {arr.dtype}")

                if np.isnan(arr).any():
                    sign_ok = False
                    errors.append(f"NaN found at {fp}")

                if np.isinf(arr).any():
                    sign_ok = False
                    errors.append(f"Inf found at {fp}")

                non_vis = arr[:, NON_VISIBILITY_INDICES]
                vis = arr[:, POSE_VISIBILITY_INDICES]

                if np.any(non_vis < -5.0) or np.any(non_vis > 5.0):
                    sign_ok = False
                    errors.append(f"Out-of-range non-visibility values at {fp}")

                if np.any(vis < 0.0) or np.any(vis > 1.0):
                    sign_ok = False
                    errors.append(f"Visibility out of [0,1] at {fp}")

        table_rows.append(
            {
                "sign": sign_name,
                "train_count": len(train_files),
                "test_count": len(test_files),
                "shape": "(30, 258)",
                "status": "PASS" if sign_ok else "FAIL",
            }
        )

    metadata_path = output_path / "metadata.json"
    if not metadata_path.exists():
        errors.append(f"Missing metadata file: {metadata_path}")
    else:
        try:
            with metadata_path.open("r", encoding="utf-8") as f:
                json.load(f)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Invalid metadata JSON ({metadata_path}): {e}")

    if errors:
        joined = "\n".join(errors[:30])
        raise RuntimeError(f"Verification failed with {len(errors)} issue(s):\n{joined}")

    return table_rows


def print_phase0_summary(audit: Dict) -> None:
    print("\n=== Phase 0: Data Audit Summary ===")
    print(f"Sign count: {audit['sign_count']}")
    print("Sign names:", ", ".join(audit["sign_names"]))
    print("Raw shape set:", audit["raw_shape_set"])

    for sign_name in audit["sign_names"]:
        stats = audit["per_sign"][sign_name]
        print(
            f"- {sign_name}: sequences={stats['sequence_count']}, "
            f"frame_count_distribution={stats['frame_count_distribution']}, "
            f"sample_shape={stats['sample_shape']}, "
            f"range=[{stats['min_value']}, {stats['max_value']}], "
            f"nan={stats['nan_frames']}, inf={stats['inf_frames']}, all_zero_frames={stats['all_zero_frames']}"
        )

    if audit["global_warnings"]:
        print("\nWarnings:")
        for w in audit["global_warnings"]:
            print(" *", w)

    if audit["global_anomalies"]:
        print("\nBlocking anomalies:")
        for a in audit["global_anomalies"]:
            print(" *", a)


def print_shapes_per_sign(dataset_by_sign: Dict[str, np.ndarray], title: str) -> None:
    print(f"\n=== {title} ===")
    for sign_name, arr in dataset_by_sign.items():
        print(f"- {sign_name}: {arr.shape}")


def print_verification_table(rows: List[Dict[str, object]]) -> None:
    print("\n=== Final Verification Summary ===")
    header = f"{'Sign':<20}{'Train':>10}{'Test':>10}{'Shape':>15}{'Status':>10}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['sign']:<20}{row['train_count']:>10}{row['test_count']:>10}"
            f"{row['shape']:>15}{row['status']:>10}"
        )


def main() -> None:
    args = parse_args()

    data_path = Path(args.data_path)
    output_path = Path(args.output_path)

    print("\nFeature structure expectation (confirmed before processing):")
    print("- Pose: 132 (33x4), Left hand: 63 (21x3), Right hand: 63 (21x3)")
    print(f"- Total per frame: {args.feature_dim}")
    print(f"- Sequence shape: ({args.sequence_length}, {args.feature_dim})")

    # Phase 0
    audit = audit_raw_data(
        data_path=data_path,
        expected_sign_count=args.expected_sign_count,
        expected_sequences_per_sign=args.expected_sequences_per_sign,
        sequence_length=args.sequence_length,
        expected_feature_dim=args.feature_dim,
        allow_legacy_1662=args.allow_legacy_1662,
    )
    print_phase0_summary(audit)

    if audit["global_anomalies"]:
        raise RuntimeError("Phase 0 failed. Resolve anomalies before continuing.")

    # Phase 1
    loaded = load_all_sequences(
        data_path=data_path,
        sign_names=audit["sign_names"],
        sequence_length=args.sequence_length,
        expected_feature_dim=args.feature_dim,
        allow_legacy_1662=args.allow_legacy_1662,
    )
    print_shapes_per_sign(loaded, "Phase 1: Loaded raw data shapes")

    # Phase 2
    processed, missing_stats = preprocess_all_sequences(loaded)
    print_shapes_per_sign(processed, "Phase 2: Preprocessed data shapes")

    print("\nMissing-body-part stats (post detection/preprocessing diagnostics):")
    for sign_name in audit["sign_names"]:
        s = missing_stats[sign_name]
        print(
            f"- {sign_name}: avg_left_missing={s['avg_left_hand_missing_ratio']:.3f}, "
            f"avg_right_missing={s['avg_right_hand_missing_ratio']:.3f}, "
            f"left_flag={s['flag_left_hand_quality_issue']}, right_flag={s['flag_right_hand_quality_issue']}"
        )

    # Phase 3
    train_raw, test_processed = split_train_test(processed, train_ratio=0.8, seed=args.seed)
    print_shapes_per_sign(train_raw, "Phase 3: Train split shapes")
    print_shapes_per_sign(test_processed, "Phase 3: Test split shapes")

    # Phase 4
    train_augmented = augment_training_data(train_raw, seed=args.seed)
    print_shapes_per_sign(train_augmented, "Phase 4: Augmented train shapes")

    # Phase 5
    label_map = {sign: idx for idx, sign in enumerate(audit["sign_names"])}

    metadata = {
        "processed_at": datetime.now().isoformat(timespec="seconds"),
        "sign_names": audit["sign_names"],
        "label_map": label_map,
        "train_counts_per_sign": {k: int(v.shape[0]) for k, v in train_augmented.items()},
        "test_counts_per_sign": {k: int(v.shape[0]) for k, v in test_processed.items()},
        "sequence_length": args.sequence_length,
        "feature_dim": args.feature_dim,
        "keypoint_layout": {
            "pose": [0, 131],
            "left_hand": [132, 194],
            "right_hand": [195, 257],
            "pose_visibility_indices": POSE_VISIBILITY_INDICES.tolist(),
        },
        "preprocessing_steps_in_order": [
            "detect_missing_blocks",
            "interpolate_missing_blocks",
            "anchor_normalization_shoulder_midpoint_width",
            "clip_non_visibility_to_minus5_plus5",
            "temporal_smoothing_window3",
            "cast_float32",
        ],
        "augmentation_types": AUGMENTATION_ORDER,
        "raw_audit": {
            "sign_count": audit["sign_count"],
            "raw_shape_set": audit["raw_shape_set"],
            "global_warnings": audit["global_warnings"],
        },
    }

    save_processed_data(
        output_path=output_path,
        train_by_sign=train_augmented,
        test_by_sign=test_processed,
        metadata=metadata,
        overwrite_output=args.overwrite_output,
    )
    print(f"\nPhase 5 complete. Saved processed dataset to: {output_path.resolve()}")

    # Phase 6
    verification_rows = verify_processed_data(
        output_path=output_path,
        sign_names=audit["sign_names"],
        expected_train_counts={k: int(v.shape[0]) for k, v in train_augmented.items()},
        expected_test_counts={k: int(v.shape[0]) for k, v in test_processed.items()},
    )
    print_verification_table(verification_rows)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
