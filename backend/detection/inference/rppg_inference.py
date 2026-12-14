# backend/detection/inference/rppg_inference.py

import argparse
import json
import shutil
import subprocess
import tempfile

from pathlib import Path

import cv2
import numpy as np
import torch

from scipy.signal import resample

from detection.preprocessing.face_detection import FaceDetector
from detection.preprocessing.face_tracking import FaceTracker
from detection.preprocessing.rgb_extraction import RGBExtractor
from detection.preprocessing.rppg import pos_method

from models.rppg_model import RPPG1DCNN


# =========================================================
# PROJECT PATHS AND CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "models"
    / "rppg"
    / "checkpoints"
    / "best_rppg_model.pt"
)

TARGET_LENGTH = 300
WINDOW_SECONDS = 10.0

MIN_VALID_RGB_FRACTION = 0.80
MIN_VALID_RGB_FRAMES = 10

MAX_INTERPOLATION_GAP_FRAMES = 3

REAL_LABEL = 0
FAKE_LABEL = 1

PREDICTION_THRESHOLD = 0.50
EPSILON = 1e-8


# =========================================================
# DEVICE
# =========================================================

def get_device():
    """Select CUDA when available; otherwise use CPU."""

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[INFO] Using CUDA: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("[INFO] Using CPU")

    return device


# =========================================================
# MODEL LOADING
# =========================================================

def load_model(checkpoint_path, device):
    """Load the trained RPPG1DCNN checkpoint."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"rPPG checkpoint not found: {checkpoint_path}"
        )

    print(f"[INFO] Loading checkpoint: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device
        )

    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    cleaned_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key.replace("module.", "", 1)

        cleaned_state_dict[key] = value

    model = RPPG1DCNN().to(device)

    model.load_state_dict(
        cleaned_state_dict,
        strict=True
    )

    model.eval()

    print("[INFO] rPPG model loaded successfully.")

    return model


# =========================================================
# VIDEO OPENING
# =========================================================

def open_video_with_fallback(video_path):
    """
    Open a video using OpenCV.

    If OpenCV cannot open the original file, attempt FFmpeg
    conversion to a temporary H.264 MP4 file.
    """

    video_path = str(video_path)

    cap = cv2.VideoCapture(video_path)

    if cap.isOpened():
        return cap, None

    cap.release()

    print("[WARNING] OpenCV could not open the video.")
    print("[INFO] Trying FFmpeg conversion...")

    ffmpeg_path = shutil.which("ffmpeg")

    if ffmpeg_path is None:
        raise RuntimeError(
            "Cannot open video and FFmpeg is not installed."
        )

    temporary_directory = tempfile.TemporaryDirectory()

    converted_path = (
        Path(temporary_directory.name) / "converted_video.mp4"
    )

    command = [
        ffmpeg_path,
        "-y",
        "-i",
        video_path,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-an",
        str(converted_path)
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0 or not converted_path.exists():
        temporary_directory.cleanup()

        raise RuntimeError(
            "FFmpeg conversion failed:\n"
            + result.stderr[-2000:]
        )

    cap = cv2.VideoCapture(str(converted_path))

    if not cap.isOpened():
        cap.release()
        temporary_directory.cleanup()

        raise RuntimeError(
            "Could not open the converted video."
        )

    print("[INFO] Video successfully converted.")

    return cap, temporary_directory


# =========================================================
# RGB VALIDATION
# =========================================================

def normalize_rgb_frame(rgb):
    """Convert an RGB measurement into a valid float32 triplet."""

    invalid_rgb = np.array(
        [np.nan, np.nan, np.nan],
        dtype=np.float32
    )

    if rgb is None:
        return invalid_rgb

    rgb = np.asarray(rgb, dtype=np.float32).reshape(-1)

    if rgb.size != 3:
        return invalid_rgb

    if not np.all(np.isfinite(rgb)):
        return invalid_rgb

    if np.any(rgb <= 0):
        return invalid_rgb

    return rgb


def find_missing_runs(valid_mask):
    """Find consecutive missing RGB measurements."""

    missing = ~valid_mask

    runs = []
    start = None

    for index, is_missing in enumerate(missing):

        if is_missing and start is None:
            start = index

        elif not is_missing and start is not None:
            end = index - 1

            runs.append(
                (start, end, end - start + 1)
            )

            start = None

    if start is not None:
        end = len(missing) - 1

        runs.append(
            (start, end, end - start + 1)
        )

    return runs


def validate_rgb_window(rgb_window):
    """
    Validate an RGB window.

    Requirements:
        - At least MIN_VALID_RGB_FRAMES valid measurements.
        - At least MIN_VALID_RGB_FRACTION valid measurements.
        - No missing measurements at the beginning or end.
        - Internal missing gaps must not exceed the allowed length.
    """

    rgb_window = np.asarray(
        rgb_window,
        dtype=np.float32
    )

    if rgb_window.ndim != 2 or rgb_window.shape[1] != 3:
        return False

    valid_mask = np.all(
        np.isfinite(rgb_window),
        axis=1
    )

    valid_count = int(np.sum(valid_mask))
    total_count = len(rgb_window)

    if total_count == 0:
        return False

    valid_fraction = valid_count / total_count

    if valid_count < MIN_VALID_RGB_FRAMES:
        return False

    if valid_fraction < MIN_VALID_RGB_FRACTION:
        return False

    if not valid_mask[0] or not valid_mask[-1]:
        return False

    missing_runs = find_missing_runs(valid_mask)

    for _, _, run_length in missing_runs:

        if run_length > MAX_INTERPOLATION_GAP_FRAMES:
            return False

    return True


def interpolate_rgb_gaps(rgb_window):
    """Interpolate short internal RGB gaps."""

    rgb_window = np.asarray(
        rgb_window,
        dtype=np.float32
    ).copy()

    if not validate_rgb_window(rgb_window):
        return None

    valid_mask = np.all(
        np.isfinite(rgb_window),
        axis=1
    )

    frame_indices = np.arange(len(rgb_window))

    for channel in range(3):

        valid_indices = frame_indices[
            np.isfinite(rgb_window[:, channel])
        ]

        if len(valid_indices) < 2:
            return None

        rgb_window[:, channel] = np.interp(
            frame_indices,
            valid_indices,
            rgb_window[valid_indices, channel]
        )

    if not np.all(np.isfinite(rgb_window)):
        return None

    return rgb_window


# =========================================================
# POS SIGNAL PREPARATION
# =========================================================

def prepare_pos_window(rgb_window, fps):
    """
    Convert an RGB window into a fixed-length rPPG signal.

    Processing:
        1. Validate RGB measurements.
        2. Interpolate short internal gaps.
        3. Apply POS.
        4. Resample to TARGET_LENGTH.
        5. Reject invalid or constant signals.
    """

    rgb_window = np.asarray(
        rgb_window,
        dtype=np.float32
    )

    if not validate_rgb_window(rgb_window):
        return None

    interpolated_rgb = interpolate_rgb_gaps(rgb_window)

    if interpolated_rgb is None:
        return None

    try:
        signal = pos_method(
            interpolated_rgb,
            fps=fps
        )

    except Exception as error:
        print(f"[WARNING] POS processing failed: {error}")
        return None

    if signal is None:
        return None

    signal = np.asarray(
        signal,
        dtype=np.float32
    ).reshape(-1)

    if len(signal) < 8:
        return None

    if not np.all(np.isfinite(signal)):
        return None

    if np.std(signal) < EPSILON:
        return None

    signal = resample(
        signal,
        TARGET_LENGTH
    ).astype(np.float32)

    if len(signal) != TARGET_LENGTH:
        return None

    if not np.all(np.isfinite(signal)):
        return None

    if np.std(signal) < EPSILON:
        return None

    return signal


# =========================================================
# MODEL PREDICTION
# =========================================================


# =========================================================
# MODEL PREDICTION
# =========================================================

def predict_window(model, signal, device):
    """
    Predict one rPPG signal window.

    Model labels:
        0 = REAL
        1 = FAKE

    The model returns raw logits, so sigmoid is applied
    to obtain the fake probability.
    """

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    if signal.shape != (TARGET_LENGTH,):
        raise ValueError(
            f"Expected signal shape ({TARGET_LENGTH},), "
            f"received {signal.shape}"
        )

    signal_tensor = torch.from_numpy(
        signal
    ).float().unsqueeze(0).to(device)

    with torch.no_grad():

        logits = model(signal_tensor)

        fake_probability = torch.sigmoid(
            logits.reshape(-1)
        ).item()

    real_probability = 1.0 - fake_probability

    predicted_label = (
        FAKE_LABEL
        if fake_probability >= PREDICTION_THRESHOLD
        else REAL_LABEL
    )

    prediction = (
        "FAKE"
        if predicted_label == FAKE_LABEL
        else "REAL"
    )

    return {
        "status": "completed",
        "prediction": prediction,
        "real_probability": real_probability,
        "fake_probability": fake_probability,
    }

# =========================================================
# PREPROCESSING COMPONENT CLEANUP
# =========================================================

def close_component(component):
    """Close a preprocessing component when it provides close()."""

    if component is None:
        return

    close_method = getattr(
        component,
        "close",
        None
    )

    if callable(close_method):

        try:
            close_method()

        except Exception as error:
            print(
                f"[WARNING] Component cleanup failed: {error}"
            )


# =========================================================
# WINDOW DIAGNOSTICS
# =========================================================

def print_window_diagnostics(
    window_index,
    rgb_window,
    detection_frames,
    candidate_frames,
    tracked_frames,
    rgb_valid_frames
):
    """Print face detection, tracking, and RGB statistics."""

    total_frames = len(rgb_window)

    print(
        f"\n[DIAGNOSTICS] Window {window_index}"
    )

    print(
        f"[DIAGNOSTICS] Frames with detected faces: "
        f"{detection_frames}/{total_frames}"
    )

    print(
        f"[DIAGNOSTICS] Frames with tracker candidates: "
        f"{candidate_frames}/{total_frames}"
    )

    print(
        f"[DIAGNOSTICS] Frames accepted by tracker: "
        f"{tracked_frames}/{total_frames}"
    )

    print(
        f"[DIAGNOSTICS] Valid RGB measurements: "
        f"{rgb_valid_frames}/{total_frames}"
    )


# =========================================================
# VIDEO INFERENCE
# =========================================================

def run_inference(
    video_path,
    checkpoint_path=DEFAULT_CHECKPOINT,
    window_seconds=WINDOW_SECONDS
):
    """
    Run complete rPPG inference on a video.

    Each complete window has an independent tracking session.

    Pipeline:

        FaceDetector
            ↓
        FaceTracker
            ↓
        RGBExtractor
            ↓
        RGB validation and interpolation
            ↓
        POS
            ↓
        RPPG1DCNN

    Final prediction is based on the mean fake probability
    across all valid windows.
    """

    video_path = Path(video_path)

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video file not found: {video_path}"
        )

    if window_seconds <= 0:
        raise ValueError(
            "window_seconds must be greater than zero."
        )

    device = get_device()

    model = load_model(
        checkpoint_path,
        device
    )

    cap = None
    temporary_directory = None

    face_detector = None
    face_tracker = None
    rgb_extractor = None

    window_predictions = []

    try:

        # -------------------------------------------------
        # 1. OPEN VIDEO
        # -------------------------------------------------

        cap, temporary_directory = open_video_with_fallback(
            video_path
        )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(
                "Could not determine the video's FPS."
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        frames_per_window = int(
            round(fps * window_seconds)
        )

        if frames_per_window < 8:
            raise RuntimeError(
                "The selected window is too short."
            )

        print(f"[INFO] Video: {video_path}")
        print(f"[INFO] FPS: {fps:.2f}")
        print(f"[INFO] Total frames: {total_frames}")

        print(
            f"[INFO] Window size: {frames_per_window} frames "
            f"({window_seconds} seconds)"
        )

        # -------------------------------------------------
        # 2. INITIALIZE PREPROCESSING COMPONENTS
        # -------------------------------------------------

        face_detector = FaceDetector()

        # The tracker is created separately for each window.
        face_tracker = None

        rgb_extractor = RGBExtractor(
            debug=False
        )

        print("[INFO] Face detection initialized.")
        print("[INFO] RGB extraction initialized.")
        print("[INFO] Face tracker will initialize per window.")

        # -------------------------------------------------
        # 3. INITIALIZE WINDOW BUFFERS
        # -------------------------------------------------

        rgb_buffer = []

        frame_index = 0
        window_index = 0

        window_detection_frames = 0
        window_candidate_frames = 0
        window_tracked_frames = 0
        window_valid_rgb_frames = 0

        # -------------------------------------------------
        # 4. PROCESS VIDEO FRAMES
        # -------------------------------------------------

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_index += 1

            # ---------------------------------------------
            # START A NEW TRACKING SESSION FOR EACH WINDOW
            # ---------------------------------------------

            if len(rgb_buffer) == 0:

                # Close the previous tracker, if any.
                close_component(face_tracker)

                # A new tracker prevents target_lost state
                # from carrying over from the previous window.
                face_tracker = FaceTracker(
                    debug=False
                )

                print(
                    f"\n[INFO] Starting tracking session "
                    f"for window {window_index + 1}"
                )

            # ---------------------------------------------
            # PROCESS CURRENT FRAME
            # ---------------------------------------------

            try:

                # 1. Detect faces.
                detected_faces = face_detector.detect_frame(
                    frame
                )

                if not isinstance(detected_faces, list):
                    detected_faces = []

                if len(detected_faces) > 0:
                    window_detection_frames += 1

                # 2. Build the dictionary expected by FaceTracker.
                detection_record = {
                    "frame_idx": frame_index,
                    "faces": detected_faces
                }

                # 3. Track the selected face.
                tracking_record = face_tracker.track_frame(
                    detection_record
                )

                if tracking_record.get("candidate_count", 0) > 0:
                    window_candidate_frames += 1

                detected = tracking_record.get("detected", False)
                track_valid = tracking_record.get("track_valid", detected)

                if detected and track_valid:
                    window_tracked_frames += 1

                # 4. Extract RGB only from a valid tracked face.
                rgb = rgb_extractor.process_frame(
                    frame,
                    tracking_record
                )

                # 5. Normalize RGB measurement.
                rgb = normalize_rgb_frame(rgb)

                if np.all(np.isfinite(rgb)):
                    window_valid_rgb_frames += 1

            except Exception as error:

                print(
                    f"[WARNING] Frame {frame_index} "
                    f"preprocessing failed: {error}"
                )

                rgb = normalize_rgb_frame(None)

            # Keep invalid measurements as NaN.
            # Do not remove them because that changes temporal positions.
            rgb_buffer.append(rgb)

            # -------------------------------------------------
            # 5. PROCESS A COMPLETE WINDOW
            # -------------------------------------------------

            if len(rgb_buffer) == frames_per_window:

                window_index += 1

                rgb_window = np.asarray(
                    rgb_buffer,
                    dtype=np.float32
                )

                valid_count = int(
                    np.sum(
                        np.all(
                            np.isfinite(rgb_window),
                            axis=1
                        )
                    )
                )

                print(
                    f"\n[INFO] Processing window {window_index}"
                )

                print(
                    f"[INFO] Valid RGB frames: "
                    f"{valid_count}/{frames_per_window}"
                )

                # Print preprocessing diagnostics.
                print_window_diagnostics(
                    window_index=window_index,
                    rgb_window=rgb_window,
                    detection_frames=window_detection_frames,
                    candidate_frames=window_candidate_frames,
                    tracked_frames=window_tracked_frames,
                    rgb_valid_frames=window_valid_rgb_frames
                )

                # ---------------------------------------------
                # VALIDATE AND PREPARE POS SIGNAL
                # ---------------------------------------------

                signal = prepare_pos_window(
                    rgb_window,
                    fps
                )

                if signal is None:

                    print(
                        f"[WARNING] Window {window_index} "
                        "is invalid. Skipping."
                    )

                else:

                    # -----------------------------------------
                    # RUN TRAINED rPPG MODEL
                    # -----------------------------------------

                    prediction = predict_window(
                        model,
                        signal,
                        device
                    )

                    prediction["window"] = window_index

                    window_predictions.append(
                        prediction
                    )

                    print(
                        f"[RESULT] Window {window_index}: "
                        f"{prediction['prediction']}"
                    )

                    print(
                        f"[RESULT] Real probability: "
                        f"{prediction['real_probability']:.4f}"
                    )

                    print(
                        f"[RESULT] Fake probability: "
                        f"{prediction['fake_probability']:.4f}"
                    )

                # ---------------------------------------------
                # RESET WINDOW DATA
                # ---------------------------------------------

                rgb_buffer = []

                window_detection_frames = 0
                window_candidate_frames = 0
                window_tracked_frames = 0
                window_valid_rgb_frames = 0

        # -------------------------------------------------
        # 6. HANDLE FINAL INCOMPLETE WINDOW
        # -------------------------------------------------

        if rgb_buffer:

            print(
                f"\n[INFO] Ignoring final incomplete window "
                f"({len(rgb_buffer)} frames)."
            )

            print_window_diagnostics(
                window_index=window_index + 1,
                rgb_window=np.asarray(
                    rgb_buffer,
                    dtype=np.float32
                ),
                detection_frames=window_detection_frames,
                candidate_frames=window_candidate_frames,
                tracked_frames=window_tracked_frames,
                rgb_valid_frames=window_valid_rgb_frames
            )

        # -------------------------------------------------
        # 7. AGGREGATE PREDICTIONS
        # -------------------------------------------------

        if not window_predictions:

            print(
                "\n[WARNING] No valid rPPG windows were found."
            )

            return {
                "status": "unavailable",
                "prediction": "UNAVAILABLE",
                "real_probability": None,
                "fake_probability": None,
                "valid_windows": 0,
                "total_windows": window_index,
                "window_predictions": []
            }

        fake_probabilities = [
            item["fake_probability"]
            for item in window_predictions
        ]

        mean_fake_probability = float(
            np.mean(fake_probabilities)
        )

        mean_real_probability = (
            1.0 - mean_fake_probability
        )

        final_prediction = (
            "FAKE"
            if mean_fake_probability >= PREDICTION_THRESHOLD
            else "REAL"
        )

        print("\n" + "=" * 55)
        print("FINAL rPPG INFERENCE RESULT")
        print("=" * 55)

        print(
            f"Prediction: {final_prediction}"
        )

        print(
            f"Real probability: {mean_real_probability:.4f}"
        )

        print(
            f"Fake probability: {mean_fake_probability:.4f}"
        )

        print(
            f"Valid windows: {len(window_predictions)}"
        )

        print(
            f"Total complete windows: {window_index}"
        )

        print("=" * 55)

        return {
            "status": "completed",
            "prediction": final_prediction,
            "real_probability": mean_real_probability,
            "fake_probability": mean_fake_probability,
            "valid_windows": len(window_predictions),
            "total_windows": window_index,
            "window_predictions": window_predictions
        }

    finally:
         # -------------------------------------------------
        # 8. PRINT ROI DIAGNOSTICS
        # -------------------------------------------------

        if rgb_extractor is not None:

            roi_extractor = getattr(
                rgb_extractor,
                "roi_extractor",
                None
            )

            print_stats = getattr(
                roi_extractor,
                "print_stats",
                None
            )

            if callable(print_stats):

                try:
                    print_stats()

                except Exception as error:
                    print(
                        f"[WARNING] Could not print ROI "
                        f"diagnostics: {error}"
                    )

        # -------------------------------------------------
        # 9. RELEASE VIDEO CAPTURE
        # -------------------------------------------------

        if cap is not None:
            cap.release()

        # -------------------------------------------------
        # 10. CLOSE PREPROCESSING COMPONENTS
        # -------------------------------------------------

        close_component(rgb_extractor)
        close_component(face_tracker)
        close_component(face_detector)

        # -------------------------------------------------
        # 11. CLEAN TEMPORARY FILES
        # -------------------------------------------------

        if temporary_directory is not None:
            temporary_directory.cleanup()

        print(
            "[INFO] Video and preprocessing resources released."
        )
        
# =========================================================
# COMMAND LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="FALSEFACET rPPG Video Inference"
    )

    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Path to the input video."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(DEFAULT_CHECKPOINT),
        help="Path to the trained rPPG checkpoint."
    )

    parser.add_argument(
        "--window_seconds",
        type=float,
        default=WINDOW_SECONDS,
        help="Duration of each rPPG processing window."
    )

    args = parser.parse_args()

    result = run_inference(
        video_path=args.video,
        checkpoint_path=args.checkpoint,
        window_seconds=args.window_seconds
    )

    print("\n[JSON RESULT]")

    print(
        json.dumps(
            result,
            indent=4
        )
    )


if __name__ == "__main__":
    main()