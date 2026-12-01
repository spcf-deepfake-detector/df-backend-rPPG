# backend/detection/inference/cnn_inference.py

import argparse
import json
from pathlib import Path
from typing import Optional, Dict, Any, List

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN

from backend.models.cnn_model import CNNNetwork


class CNNInference:
    """
    FALSEFACET CNN Inference.

    Existing CNN architecture and checkpoint are preserved.

    Class mapping:
        0 = FAKE
        1 = REAL

    Dual-view inference:
        1. Face crop
        2. Full frame

    If both views disagree, the final prediction is UNCERTAIN.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        use_face_detection: bool = True,
        device: Optional[str] = None,
        temperature: float = 2.0,
        threshold: float = 0.5,
    ):

        # --------------------------------------------------
        # DEVICE
        # --------------------------------------------------

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        if temperature <= 0:
            raise ValueError("Temperature must be greater than zero.")

        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.temperature = float(temperature)
        self.threshold = float(threshold)

        # --------------------------------------------------
        # CHECKPOINT
        # --------------------------------------------------

        project_root = Path(__file__).resolve().parents[3]

        if model_path is None:
            model_path = (
                project_root
                / "models"
                / "cnn"
                / "checkpoints"
                / "best_model.pt"
            )

        self.model_path = Path(model_path).expanduser().resolve()

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"CNN checkpoint not found: {self.model_path}"
            )

        # --------------------------------------------------
        # LOAD MODEL
        # --------------------------------------------------

        self.model = CNNNetwork()

        checkpoint = torch.load(
            self.model_path,
            map_location="cpu",
            weights_only=True,
        )

        if not isinstance(checkpoint, dict):
            raise TypeError("Invalid checkpoint format.")

        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]

        else:
            state_dict = checkpoint

        if not isinstance(state_dict, dict):
            raise TypeError("Invalid model state dictionary.")

        # Support DataParallel checkpoints.
        if state_dict and all(
            key.startswith("module.") for key in state_dict
        ):
            state_dict = {
                key[len("module."):]: value
                for key, value in state_dict.items()
            }

        self.model.load_state_dict(state_dict, strict=True)

        self.model.to(self.device)
        self.model.eval()

        # --------------------------------------------------
        # FACE DETECTOR
        # --------------------------------------------------

        self.use_face_detection = use_face_detection

        self.face_detector = None

        if self.use_face_detection:
            self.face_detector = MTCNN(
                image_size=128,
                margin=20,
                min_face_size=40,
                thresholds=[0.6, 0.7, 0.7],
                factor=0.709,
                keep_all=True,
                device=self.device,
            )

        print("CNN model loaded successfully.")
        print(f"Checkpoint: {self.model_path}")
        print(f"Device: {self.device}")
        print(f"Face detection: {self.use_face_detection}")
        print(f"Temperature: {self.temperature}")

    # ======================================================
    # IMAGE CONVERSION
    # ======================================================

    @staticmethod
    def _to_tensor(image: np.ndarray) -> torch.Tensor:
        """
        Equivalent to torchvision.transforms.ToTensor().

        RGB uint8 image -> float tensor [0, 1].
        """

        image = np.ascontiguousarray(image)

        tensor = torch.from_numpy(image)

        tensor = tensor.permute(2, 0, 1).float() / 255.0

        return tensor

    @staticmethod
    def _resize(image: np.ndarray) -> np.ndarray:

        return cv2.resize(
            image,
            (128, 128),
            interpolation=cv2.INTER_AREA,
        )

    # ======================================================
    # FACE DETECTION
    # ======================================================

    def detect_faces(
        self,
        frame_rgb: np.ndarray,
    ) -> List[np.ndarray]:
        """
        Detect faces and return valid bounding boxes.

        Selects the largest valid face for the primary
        face-crop prediction.
        """

        if self.face_detector is None:
            return []

        try:
            boxes, probabilities = self.face_detector.detect(frame_rgb)

        except Exception as error:
            print(f"Face detection error: {error}")
            return []

        if boxes is None:
            return []

        height, width = frame_rgb.shape[:2]

        valid_boxes = []

        for box in boxes:

            if box is None:
                continue

            x1, y1, x2, y2 = map(int, box)

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(width, x2)
            y2 = min(height, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            if (x2 - x1) < 10 or (y2 - y1) < 10:
                continue

            valid_boxes.append(
                np.array([x1, y1, x2, y2])
            )

        # Largest face first.
        valid_boxes.sort(
            key=lambda box: (
                (box[2] - box[0]) *
                (box[3] - box[1])
            ),
            reverse=True,
        )

        return valid_boxes

    # ======================================================
    # PREPROCESSING
    # ======================================================

    def preprocess_frame(
        self,
        frame: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Generate full-frame and face-crop inputs.

        No ImageNet normalization is applied.

        Returns:
            {
                "full_frame": tensor,
                "face": tensor or None,
                "face_count": int
            }
        """

        if frame is None or frame.size == 0:
            raise ValueError("Empty image frame.")

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        # Full-frame input.
        full_frame = self._resize(frame_rgb)

        full_tensor = self._to_tensor(full_frame)

        face_tensor = None
        face_count = 0

        if self.use_face_detection:

            boxes = self.detect_faces(frame_rgb)

            face_count = len(boxes)

            if boxes:

                # Largest detected face.
                x1, y1, x2, y2 = boxes[0]

                face_crop = frame_rgb[y1:y2, x1:x2]

                if face_crop.size > 0:

                    face_crop = self._resize(face_crop)

                    face_tensor = self._to_tensor(face_crop)

        return {
            "full_frame": full_tensor,
            "face": face_tensor,
            "face_count": face_count,
        }

    # ======================================================
    # CNN PREDICTION
    # ======================================================

    def predict_tensor(
        self,
        tensor: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Run the existing CNN on one image view.
        """

        tensor = tensor.unsqueeze(0).to(self.device)

        self.model.eval()

        with torch.inference_mode():

            logits = self.model(
                tensor,
                temperature=self.temperature,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

        fake_probability = float(probabilities[0, 0].item())
        real_probability = float(probabilities[0, 1].item())

        fake_logit = float(logits[0, 0].item())
        real_logit = float(logits[0, 1].item())

        if real_probability > self.threshold:
            prediction = "REAL"
            confidence = real_probability
        else:
            prediction = "FAKE"
            confidence = fake_probability

        return {
            "prediction": prediction,
            "confidence": confidence,
            "fake_ratio": fake_probability,
            "real_prob": real_probability,
            "fake_logit": fake_logit,
            "real_logit": real_logit,
        }

    # ======================================================
    # DUAL-VIEW PREDICTION
    # ======================================================

    def predict_frame(
        self,
        frame: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Analyze full-frame and face-crop views.

        If both views agree:
            Return their shared prediction.

        If they disagree:
            Return UNCERTAIN.

        The probabilities from each view remain separate.
        """

        inputs = self.preprocess_frame(frame)

        # Always analyze the full frame.
        full_result = self.predict_tensor(
            inputs["full_frame"]
        )

        face_result = None

        if inputs["face"] is not None:

            face_result = self.predict_tensor(
                inputs["face"]
            )

        # --------------------------------------------------
        # NO FACE DETECTED
        # --------------------------------------------------

        if face_result is None:

            return {
                "prediction": full_result["prediction"],
                "confidence": full_result["confidence"],
                "fake_ratio": full_result["fake_ratio"],
                "real_prob": full_result["real_prob"],
                "fake_logit": full_result["fake_logit"],
                "real_logit": full_result["real_logit"],
                "face_prediction": "NOT_AVAILABLE",
                "full_frame_prediction": full_result["prediction"],
                "face_count": inputs["face_count"],
                "views_agree": None,
                "decision_reason": "Full-frame prediction only.",
            }

        # --------------------------------------------------
        # COMPARE BOTH VIEWS
        # --------------------------------------------------

        views_agree = (
            face_result["prediction"]
            == full_result["prediction"]
        )

        # --------------------------------------------------
        # BOTH VIEWS AGREE
        # --------------------------------------------------

        if views_agree:

            # Average probabilities for the final score.
            # Preserve each original view separately.
            fake_probability = (
                face_result["fake_ratio"]
                + full_result["fake_ratio"]
            ) / 2.0

            real_probability = (
                face_result["real_prob"]
                + full_result["real_prob"]
            ) / 2.0

            prediction = face_result["prediction"]

            confidence = max(
                fake_probability,
                real_probability,
            )

            decision_reason = "Face and full-frame predictions agree."

        # --------------------------------------------------
        # VIEWS DISAGREE
        # --------------------------------------------------

        else:

            # The two views can disagree because the face crop and
            # the surrounding frame contain different visual evidence.
            # Combine their class scores instead of automatically
            # returning UNCERTAIN.
            fake_probability = (
                face_result["fake_ratio"]
                + full_result["fake_ratio"]
            ) / 2.0

            real_probability = (
                face_result["real_prob"]
                + full_result["real_prob"]
            ) / 2.0

            prediction = (
                "REAL"
                if real_probability > self.threshold
                else "FAKE"
            )

            confidence = max(fake_probability, real_probability)

            decision_reason = (
                "Face and full-frame predictions disagree; "
                "final prediction uses the average of both views."
            )

        return {
            "prediction": prediction,
            "confidence": confidence,
            "fake_ratio": fake_probability,
            "real_prob": real_probability,

            "face_prediction": face_result["prediction"],
            "face_confidence": face_result["confidence"],
            "face_fake_ratio": face_result["fake_ratio"],
            "face_real_prob": face_result["real_prob"],
            "face_fake_logit": face_result["fake_logit"],
            "face_real_logit": face_result["real_logit"],

            "full_frame_prediction": full_result["prediction"],
            "full_frame_confidence": full_result["confidence"],
            "full_frame_fake_ratio": full_result["fake_ratio"],
            "full_frame_real_prob": full_result["real_prob"],
            "full_frame_fake_logit": full_result["fake_logit"],
            "full_frame_real_logit": full_result["real_logit"],

            "face_count": inputs["face_count"],
            "views_agree": views_agree,
            "decision_reason": decision_reason,
        }

    # ======================================================
    # IMAGE INFERENCE
    # ======================================================

    def predict_image(
        self,
        image_path: str,
    ) -> Dict[str, Any]:

        image_path = Path(image_path).expanduser()

        if not image_path.is_file():

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": "Image file not found",
            }

        frame = cv2.imread(str(image_path))

        if frame is None:

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": "Could not read image",
            }

        try:

            result = self.predict_frame(frame)

            result["input_type"] = "image"

            return result

        except Exception as error:

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": str(error),
            }

    # ======================================================
    # VIDEO INFERENCE
    # ======================================================

    def predict_video(
        self,
        video_path: str,
        sample_rate: int = 1,
    ) -> Dict[str, Any]:

        video_path = Path(video_path).expanduser()

        if not video_path.is_file():

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": "Video file not found",
            }

        if sample_rate < 1:
            raise ValueError("sample_rate must be at least 1.")

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": "Could not open video",
            }

        full_fake_probs = []
        full_real_probs = []

        face_fake_probs = []
        face_real_probs = []

        total_frames = 0
        valid_frames = 0
        face_frames = 0

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                if total_frames % sample_rate == 0:

                    result = self.predict_frame(frame)

                    if result["prediction"] != "UNKNOWN":

                        valid_frames += 1

                        full_fake_probs.append(
                            result["full_frame_fake_ratio"]
                            if "full_frame_fake_ratio" in result
                            else result["fake_ratio"]
                        )

                        full_real_probs.append(
                            result["full_frame_real_prob"]
                            if "full_frame_real_prob" in result
                            else result["real_prob"]
                        )

                        if result.get("face_prediction") not in (
                            None,
                            "NOT_AVAILABLE",
                        ):

                            face_frames += 1

                            face_fake_probs.append(
                                result["face_fake_ratio"]
                            )

                            face_real_probs.append(
                                result["face_real_prob"]
                            )

                total_frames += 1

        finally:
            cap.release()

        if valid_frames == 0:

            return {
                "prediction": "UNKNOWN",
                "confidence": 0.0,
                "error": "No valid frames processed",
                "total_frames": total_frames,
                "valid_frames": 0,
            }

        # --------------------------------------------------
        # AGGREGATE FULL-FRAME VIEW
        # --------------------------------------------------

        avg_full_fake = float(np.mean(full_fake_probs))
        avg_full_real = float(np.mean(full_real_probs))

        full_prediction = (
            "REAL"
            if avg_full_real > self.threshold
            else "FAKE"
        )

        # --------------------------------------------------
        # AGGREGATE FACE VIEW
        # --------------------------------------------------

        avg_face_fake = None
        avg_face_real = None
        face_prediction = "NOT_AVAILABLE"

        if face_frames > 0:

            avg_face_fake = float(np.mean(face_fake_probs))
            avg_face_real = float(np.mean(face_real_probs))

            face_prediction = (
                "REAL"
                if avg_face_real > self.threshold
                else "FAKE"
            )

        # --------------------------------------------------
        # FINAL DECISION
        # --------------------------------------------------

        if face_frames == 0:

            prediction = full_prediction

            fake_probability = avg_full_fake
            real_probability = avg_full_real

            confidence = max(
                fake_probability,
                real_probability,
            )

            views_agree = None

        elif face_prediction == full_prediction:

            prediction = face_prediction

            fake_probability = (
                avg_face_fake + avg_full_fake
            ) / 2.0

            real_probability = (
                avg_face_real + avg_full_real
            ) / 2.0

            confidence = max(
                fake_probability,
                real_probability,
            )

            views_agree = True

        else:

            # Keep image and video decision logic consistent:
            # average the face and full-frame probabilities.
            fake_probability = (
                avg_face_fake + avg_full_fake
            ) / 2.0

            real_probability = (
                avg_face_real + avg_full_real
            ) / 2.0

            prediction = (
                "REAL"
                if real_probability > self.threshold
                else "FAKE"
            )

            confidence = max(fake_probability, real_probability)
            views_agree = False

        return {
            "prediction": prediction,
            "confidence": confidence,
            "fake_ratio": fake_probability,
            "real_prob": real_probability,

            "face_prediction": face_prediction,
            "face_fake_ratio": avg_face_fake,
            "face_real_prob": avg_face_real,

            "full_frame_prediction": full_prediction,
            "full_frame_fake_ratio": avg_full_fake,
            "full_frame_real_prob": avg_full_real,

            "views_agree": views_agree,
            "decision_reason": (
                "Face and full-frame predictions agree."
                if views_agree is True
                else (
                    "Full-frame prediction only."
                    if views_agree is None
                    else "Face and full-frame predictions disagree; "
                         "final prediction uses the average of both views."
                )
            ),

            "total_frames": total_frames,
            "valid_frames": valid_frames,
            "face_frames": face_frames,

            "input_type": "video",
        }


# ==========================================================
# COMMAND LINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description="FALSEFACET CNN Inference"
    )

    parser.add_argument(
        "--image",
        type=str,
        help="Image path",
    )

    parser.add_argument(
        "--video",
        type=str,
        help="Video path",
    )

    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="CNN checkpoint path",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=1,
        help="Process every Nth video frame",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="REAL probability decision threshold",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=2.0,
        help="Softmax temperature",
    )

    parser.add_argument(
        "--no-face-detection",
        action="store_true",
        help="Disable MTCNN",
    )

    args = parser.parse_args()

    if not args.image and not args.video:
        parser.error("Provide --image or --video.")

    if args.image and args.video:
        parser.error("Provide only one input at a time.")

    predictor = CNNInference(
        model_path=args.model_path,
        use_face_detection=not args.no_face_detection,
        temperature=args.temperature,
        threshold=args.threshold,
    )

    if args.image:

        results = predictor.predict_image(args.image)

    else:

        results = predictor.predict_video(
            args.video,
            sample_rate=args.sample_rate,
        )

    print(json.dumps(results, indent=4))


if __name__ == "__main__":
    main()

#python -m backend.detection.inference.cnn_inference --image "/home/macs/Downloads/real_and_fake_face/training_real/real_00022.jpg"