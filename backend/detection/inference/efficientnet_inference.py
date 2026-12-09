import os
from pathlib import Path
from typing import Optional, Dict, Any

import cv2
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from models.efficientnet_model import EfficientNetModel


class EfficientNetInference:
    """
    FALSEFACET EfficientNet-B3 Inference.

    Supports:
        - Image detection
        - Video detection

    Training preprocessing:
        Resize: 300x300
        ImageNet normalization

    Class labels:
        Loaded automatically from checkpoint.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None
    ):

        # =================================
        # DEVICE
        # =================================

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # =================================
        # CHECKPOINT PATH
        # =================================

        if checkpoint_path is None:

            checkpoint_path = (
                Path(__file__).resolve().parents[3]
                / "models"
                / "efficienet_cnn"
                / "checkpoints"
                / "efficientnet.pt"
            )

        self.checkpoint_path = str(checkpoint_path)

        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(
                f"EfficientNet checkpoint not found: "
                f"{self.checkpoint_path}"
            )

        print("[EfficientNet] Loading checkpoint...")

        # =================================
        # LOAD CHECKPOINT
        # =================================

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        self.classes = checkpoint["classes"]
        self.class_to_idx = checkpoint["class_to_idx"]

        # =================================
        # CLASS INDEX
        # =================================

        self.idx_to_class = {
            int(index): str(class_name).upper()
            for class_name, index in self.class_to_idx.items()
        }

        self.real_index = None
        self.fake_index = None

        for index, class_name in self.idx_to_class.items():

            if class_name in ["REAL", "REAL_FACE", "GENUINE"]:
                self.real_index = index

            elif class_name in ["FAKE", "FAKE_FACE", "DEEPFAKE"]:
                self.fake_index = index

        if self.real_index is None or self.fake_index is None:
            raise ValueError(
                "Could not identify REAL and FAKE classes. "
                f"Checkpoint classes: {self.idx_to_class}"
            )

        # =================================
        # BUILD MODEL
        # =================================

        self.model = EfficientNetModel(
            num_classes=2,
            pretrained=False
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        # =================================
        # VALIDATION INFORMATION
        # =================================

        self.val_accuracy = checkpoint.get(
            "val_accuracy",
            None
        )

        # =================================
        # PREPROCESSING
        # =================================

        self.transform = transforms.Compose([

            transforms.Resize((300, 300)),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )

        ])

        print("[EfficientNet] Model loaded successfully.")
        print("[EfficientNet] Device:", self.device)
        print("[EfficientNet] Classes:", self.idx_to_class)
        print("[EfficientNet] Validation accuracy:", self.val_accuracy)

    # =================================
    # PREDICTION HELPER
    # =================================

    def _predict_tensor(self, image_tensor):

        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        with torch.no_grad():

            outputs = self.model(image_tensor)

            probabilities = F.softmax(outputs, dim=1)

        probabilities = probabilities.squeeze(0).cpu()

        real_probability = float(
            probabilities[self.real_index].item()
        )

        fake_probability = float(
            probabilities[self.fake_index].item()
        )

        prediction_index = int(
            torch.argmax(probabilities).item()
        )

        prediction = self.idx_to_class[prediction_index]

        confidence = float(
            probabilities[prediction_index].item()
        )

        return {
            "prediction": prediction,
            "class_id": prediction_index,
            "confidence": confidence,
            "real_probability": real_probability,
            "fake_probability": fake_probability
        }

    # =================================
    # IMAGE INFERENCE
    # =================================

    def predict_image(self, image_path: str) -> Dict[str, Any]:

        if not os.path.exists(image_path):
            raise FileNotFoundError(image_path)

        image = Image.open(image_path).convert("RGB")

        image_tensor = self.transform(image)

        result = self._predict_tensor(image_tensor)

        result.update({

            "status": "completed",
            "input_type": "image",
            "model": "EfficientNet-B3",
            "image_path": str(image_path)

        })

        return result

    # =================================
    # VIDEO INFERENCE
    # =================================

    def predict_video(
        self,
        video_path: str,
        sample_rate: int = 10,
        max_frames: Optional[int] = None
    ) -> Dict[str, Any]:

        if not os.path.exists(video_path):
            raise FileNotFoundError(video_path)

        if sample_rate < 1:
            raise ValueError("sample_rate must be at least 1")

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video.")

        frame_predictions = []

        real_scores = []
        fake_scores = []

        frame_index = 0
        processed_frames = 0

        try:

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                if frame_index % sample_rate == 0:

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    pil_image = Image.fromarray(rgb_frame)

                    image_tensor = self.transform(pil_image)

                    result = self._predict_tensor(image_tensor)

                    real_scores.append(
                        result["real_probability"]
                    )

                    fake_scores.append(
                        result["fake_probability"]
                    )

                    frame_predictions.append({

                        "frame_index": frame_index,
                        "prediction": result["prediction"],
                        "confidence": result["confidence"],
                        "real_probability": result["real_probability"],
                        "fake_probability": result["fake_probability"]

                    })

                    processed_frames += 1

                    if (
                        max_frames is not None
                        and processed_frames >= max_frames
                    ):
                        break

                frame_index += 1

        finally:

            cap.release()

        if not fake_scores:

            return {

                "status": "failed",
                "prediction": "UNAVAILABLE",
                "error": "No frames could be processed.",
                "input_type": "video",
                "processed_frames": 0

            }

        # =================================
        # VIDEO PROBABILITY FUSION
        # =================================

        avg_real_probability = sum(real_scores) / len(real_scores)

        avg_fake_probability = sum(fake_scores) / len(fake_scores)

        prediction = (
            self.idx_to_class[self.fake_index]
            if avg_fake_probability > avg_real_probability
            else self.idx_to_class[self.real_index]
        )

        confidence = max(
            avg_real_probability,
            avg_fake_probability
        )

        return {

            "status": "completed",
            "prediction": prediction,
            "confidence": confidence,

            "real_probability": avg_real_probability,
            "fake_probability": avg_fake_probability,

            "input_type": "video",
            "model": "EfficientNet-B3",

            "processed_frames": processed_frames,

            "frame_predictions": frame_predictions

        }

# =================================
# COMMAND LINE INTERFACE
# =================================

if __name__ == "__main__":

    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="FALSEFACET EfficientNet-B3 Inference"
    )

    parser.add_argument("--image", type=str)
    parser.add_argument("--video", type=str)

    args = parser.parse_args()

    if not args.image and not args.video:
        parser.error("Provide either --image or --video")

    model = EfficientNetInference()

    if args.image:
        result = model.predict_image(args.image)

    else:
        result = model.predict_video(args.video)

    if args.video:

        print("\n========== EfficientNet VIDEO RESULT ==========")

        print(f"REAL ACCURACY: {result['real_probability'] * 100:.2f}%")
        print(f"FAKE ACCURACY: {result['fake_probability'] * 100:.2f}%")

        print("-----------------------------------------------")
        print(f"FINAL PREDICTION: {result['prediction']}")
        print("================================================")

    else:
        print("\n[EfficientNet IMAGE RESULT]")
        print(json.dumps(result, indent=4))

# python -m detection.inference.efficientnet_inference --image "/home/macs/Downloads/real_and_fake_face/training_real/real_00022.jpg"
# python -m detection.inference.efficientnet_inference --video "/home/macs/Downloads/deepfake_video.mp4"