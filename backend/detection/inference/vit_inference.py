
# backend/detection/inference/vit_inference.py

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image, ImageDraw, ImageFont


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = PROJECT_ROOT / "backend"

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from models.vit_model import ViTModel


# ============================================================
# VIT INFERENCE
# ============================================================

class ViTInference:
    """
    FALSEFACET Vision Transformer Inference.

    Class mapping:
        0 = REAL
        1 = FAKE

    Supports:
        - Single image inference
        - Video inference
        - Frame sampling
        - Probability aggregation
        - Prediction visualization
        - JSON output
    """

    IMAGE_SIZE = 224

    LABELS = {
        0: "REAL",
        1: "FAKE",
    }

    SUPPORTED_IMAGE_EXTENSIONS = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".webp", ".tif", ".tiff",
    }

    SUPPORTED_VIDEO_EXTENSIONS = {
        ".mp4", ".avi", ".mov", ".mkv",
        ".webm", ".mpeg", ".mpg",
    }

    def __init__(
        self,
        checkpoint_path=None,
        device=None,
        output_dir=None,
    ):

        self.project_root = PROJECT_ROOT

        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path
            else (
                self.project_root
                / "models"
                / "vit"
                / "checkpoints"
                / "vit_best.pt"
            )
        )

        self.output_dir = (
            Path(output_dir)
            if output_dir
            else self.project_root / "generated_outputs"
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"ViT checkpoint not found: {self.checkpoint_path}"
            )

        print("\n" + "=" * 60)
        print("FALSEFACET - ViT INFERENCE")
        print("=" * 60)

        print(f"Checkpoint : {self.checkpoint_path}")
        print(f"Device     : {self.device}")
        print(f"Class 0    : {self.LABELS[0]}")
        print(f"Class 1    : {self.LABELS[1]}")

        # Load the existing trained model.
        self.model_wrapper = ViTModel(
            checkpoint_path=str(self.checkpoint_path),
            device=str(self.device),
        )

        self.model = self.model_wrapper.model
        self.model.to(self.device)
        self.model.eval()

        print("ViT model loaded successfully.")
        print("=" * 60 + "\n")

    # ========================================================
    # IMAGE VALIDATION AND CONVERSION
    # ========================================================

    @staticmethod
    def validate_image_path(image_path):

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image not found: {image_path}"
            )

        if (
            image_path.suffix.lower()
            not in ViTInference.SUPPORTED_IMAGE_EXTENSIONS
        ):
            raise ValueError(
                f"Unsupported image format: {image_path.suffix}"
            )

        return image_path

    @staticmethod
    def _to_pil_image(image):
        """
        Converts supported image inputs into RGB PIL images.

        NumPy arrays are assumed to be RGB.
        OpenCV video frames are converted to RGB before calling
        this method.
        """

        if isinstance(image, (str, Path)):

            with Image.open(image) as opened_image:
                return opened_image.convert("RGB")

        if isinstance(image, np.ndarray):

            if image.size == 0:
                raise ValueError("Received an empty image array.")

            if image.dtype != np.uint8:
                image = np.clip(image, 0, 255).astype(np.uint8)

            return Image.fromarray(image).convert("RGB")

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        raise TypeError(
            "Image must be a path, NumPy array, or PIL Image."
        )

    # ========================================================
    # IMAGE PREPROCESSING
    # ========================================================

    def preprocess_image(self, image):
        """
        Uses the preprocessing pipeline defined in ViTModel.

        Do not introduce a separate normalization pipeline here.
        Training and inference preprocessing must remain consistent.
        """

        image = self._to_pil_image(image)

        tensor = self.model_wrapper.preprocess_image(image)

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                "ViTModel.preprocess_image() must return a PyTorch tensor."
            )

        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim != 4:
            raise ValueError(
                f"Unexpected image tensor shape: {tuple(tensor.shape)}"
            )

        if tensor.shape[0] != 1:
            raise ValueError(
                "Single-image inference expects a batch size of 1."
            )

        return tensor.to(self.device)

    # ========================================================
    # SINGLE IMAGE PREDICTION
    # ========================================================

    def _predict(self, image):
        """
        Runs one image directly through the loaded ViT model.

        Class mapping:
            0 = REAL
            1 = FAKE

        The final probabilities are calculated directly from
        the model logits using softmax.
        """

        image = self._to_pil_image(image)

        # ----------------------------------------------------
        # 1. Apply the existing ViT preprocessing
        # ----------------------------------------------------

        input_tensor = self.preprocess_image(image)

        # ----------------------------------------------------
        # 2. Run the trained model
        # ----------------------------------------------------

        with torch.inference_mode():

            outputs = self.model(
                pixel_values=input_tensor
            )

            logits = outputs.logits

            if logits.ndim != 2:
                raise ValueError(
                    f"Unexpected ViT logits shape: {tuple(logits.shape)}"
                )

            if logits.shape[0] != 1 or logits.shape[1] != 2:
                raise ValueError(
                    "ViT must return logits with shape [1, 2]. "
                    f"Received: {tuple(logits.shape)}"
                )

            # Calculate probabilities from the original logits.
            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )[0]

        # ----------------------------------------------------
        # 3. Convert probabilities to CPU values
        # ----------------------------------------------------

        probabilities = probabilities.detach().cpu().numpy()

        if not np.all(np.isfinite(probabilities)):
            raise ValueError(
                "ViT returned invalid probabilities."
            )

        if np.any(probabilities < 0) or np.any(probabilities > 1):
            raise ValueError(
                "ViT probabilities are outside the valid range."
            )

        probability_sum = float(probabilities.sum())

        if probability_sum <= 0:
            raise ValueError(
                "ViT returned an invalid probability sum."
            )

        # Normalize to ensure the probabilities sum to 1.
        probabilities = probabilities / probability_sum

        # ----------------------------------------------------
        # 4. Determine the predicted class
        # ----------------------------------------------------

        class_id = int(np.argmax(probabilities))

        if class_id not in self.LABELS:
            raise ValueError(
                f"Unexpected class ID: {class_id}"
            )

        prediction = self.LABELS[class_id]

        # ----------------------------------------------------
        # 5. Extract semantic probabilities
        # ----------------------------------------------------

        # Preserve the trained class mapping:
        # Index 0 = REAL
        # Index 1 = FAKE

        real_probability = float(probabilities[0])
        fake_probability = float(probabilities[1])

        confidence = float(probabilities[class_id])

        # ----------------------------------------------------
        # 6. Return prediction
        # ----------------------------------------------------

        return {
            "prediction": prediction,
            "class_id": class_id,
            "confidence": confidence,

            "real_probability": real_probability,
            "fake_probability": fake_probability,

            "real_percentage": real_probability * 100,
            "fake_percentage": fake_probability * 100,

            "probabilities": probabilities.tolist(),
        }

    # ========================================================
    # VISUALIZATION
    # ========================================================

    def create_visualization(
        self,
        image,
        result,
        output_path,
    ):

        image = self._to_pil_image(image)
        image.thumbnail((700, 700))

        panel_width = 700
        panel_height = 180

        canvas = Image.new(
            "RGB",
            (panel_width, image.height + panel_height),
            "white",
        )

        canvas.paste(image, (0, 0))

        draw = ImageDraw.Draw(canvas)

        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                22,
            )
        except OSError:
            font = ImageFont.load_default()

        prediction = result["prediction"]

        draw.text(
            (20, image.height + 15),
            f"Prediction: {prediction}",
            fill="black",
            font=font,
        )

        draw.text(
            (20, image.height + 55),
            f"Confidence: {result['confidence'] * 100:.2f}%",
            fill="black",
            font=font,
        )

        draw.text(
            (20, image.height + 95),
            f"REAL: {result['real_percentage']:.2f}%",
            fill="black",
            font=font,
        )

        draw.text(
            (20, image.height + 130),
            f"FAKE: {result['fake_percentage']:.2f}%",
            fill="black",
            font=font,
        )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        canvas.save(output_path)

        return str(output_path)

    # ========================================================
    # SINGLE IMAGE INFERENCE
    # ========================================================

    def predict_image(
        self,
        image_path,
        save_visualization=True,
    ):

        image_path = self.validate_image_path(image_path)

        print(f"Analyzing image: {image_path}")

        with Image.open(image_path) as opened_image:
            image = opened_image.convert("RGB")

        result = self._predict(image)

        visualization_path = None

        if save_visualization:

            visualization_path = (
                self.output_dir
                / f"{image_path.stem}_vit_result.jpg"
            )

            visualization_path = self.create_visualization(
                image=image,
                result=result,
                output_path=visualization_path,
            )

        return {
            "model": "ViT",

            "file_type": "image",
            "file_name": image_path.name,
            "file_path": str(image_path),

            "prediction": result["prediction"],
            "class_id": result["class_id"],

            "confidence": result["confidence"],

            "real_probability": result["real_probability"],
            "fake_probability": result["fake_probability"],

            "real_percentage": result["real_percentage"],
            "fake_percentage": result["fake_percentage"],

            "visualization": visualization_path,

            "status": "completed",
        }

    # ========================================================
    # VIDEO INFERENCE
    # ========================================================

    def predict_video(
        self,
        video_path,
        sample_rate=10,
        max_frames=None,
        save_frame_analyses=False,
    ):
        """
        Analyzes a video by sampling frames.

        sample_rate:
            Analyze every Nth frame.

        Video-level probabilities:
            Average the sampled frame probabilities.

        Class mapping:
            0 = REAL
            1 = FAKE
        """

        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        if (
            video_path.suffix.lower()
            not in self.SUPPORTED_VIDEO_EXTENSIONS
        ):
            raise ValueError(
                f"Unsupported video format: {video_path.suffix}"
            )

        if sample_rate < 1:
            raise ValueError(
                "sample_rate must be at least 1."
            )

        if max_frames is not None and max_frames < 1:
            raise ValueError(
                "max_frames must be at least 1."
            )

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            cap.get(cv2.CAP_PROP_FPS)
        )

        if not np.isfinite(fps) or fps < 0:
            fps = 0.0

        frame_results = []

        real_probabilities = []
        fake_probabilities = []

        real_frame_count = 0
        fake_frame_count = 0

        frame_index = 0
        analyzed_frames = 0

        print(f"Analyzing video: {video_path}")
        print(f"Total frames: {total_frames}")
        print(f"FPS: {fps:.2f}")
        print(f"Sample rate: Every {sample_rate} frames")

        try:

            while True:

                success, frame = cap.read()

                if not success:
                    break

                if frame_index % sample_rate == 0:

                    # OpenCV frames are BGR.
                    # Convert them to RGB before inference.

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB,
                    )

                    pil_image = Image.fromarray(rgb_frame)

                    result = self._predict(pil_image)

                    real_probabilities.append(
                        result["real_probability"]
                    )

                    fake_probabilities.append(
                        result["fake_probability"]
                    )

                    # Count each frame according to its actual
                    # predicted class, not separate probability
                    # threshold comparisons.

                    if result["class_id"] == 0:
                        real_frame_count += 1
                    else:
                        fake_frame_count += 1

                    analyzed_frames += 1

                    if save_frame_analyses:

                        frame_results.append({
                            "frame_number": frame_index,
                            "prediction": result["prediction"],
                            "class_id": result["class_id"],
                            "confidence": result["confidence"],
                            "real_probability": result["real_probability"],
                            "fake_probability": result["fake_probability"],
                        })

                    if analyzed_frames % 10 == 0:

                        print(
                            f"Analyzed {analyzed_frames} frames..."
                        )

                    if (
                        max_frames is not None
                        and analyzed_frames >= max_frames
                    ):
                        break

                frame_index += 1

        finally:
            cap.release()

        if analyzed_frames == 0:
            raise RuntimeError(
                "No video frames were successfully analyzed."
            )

        # ====================================================
        # VIDEO-LEVEL PROBABILITY AGGREGATION
        # ====================================================

        average_real_probability = float(
            np.mean(real_probabilities)
        )

        average_fake_probability = float(
            np.mean(fake_probabilities)
        )

        probability_sum = (
            average_real_probability
            + average_fake_probability
        )

        if (
            not np.isfinite(probability_sum)
            or probability_sum <= 0
        ):
            raise ValueError(
                "Invalid aggregated video probabilities."
            )

        average_real_probability /= probability_sum
        average_fake_probability /= probability_sum

        video_probabilities = np.array(
            [
                average_real_probability,
                average_fake_probability,
            ],
            dtype=np.float64,
        )

        # Class 0 = REAL
        # Class 1 = FAKE

        predicted_class = int(
            np.argmax(video_probabilities)
        )

        prediction = self.LABELS[predicted_class]

        confidence = float(
            video_probabilities[predicted_class]
        )

        fake_frame_ratio = (
            fake_frame_count / analyzed_frames
        )

        real_frame_ratio = (
            real_frame_count / analyzed_frames
        )

        return {
            "model": "ViT",

            "file_type": "video",
            "file_name": video_path.name,
            "file_path": str(video_path),

            "prediction": prediction,
            "class_id": predicted_class,

            "confidence": confidence,

            "real_probability": average_real_probability,
            "fake_probability": average_fake_probability,

            "real_percentage": average_real_probability * 100,
            "fake_percentage": average_fake_probability * 100,

            "total_frames": total_frames,
            "analyzed_frames": analyzed_frames,

            "fps": fps,
            "sample_rate": sample_rate,

            "real_frames": real_frame_count,
            "fake_frames": fake_frame_count,

            "real_frame_ratio": real_frame_ratio,
            "fake_frame_ratio": fake_frame_ratio,

            "frame_analyses": (
                frame_results
                if save_frame_analyses
                else None
            ),

            "status": "completed",
        }


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="FALSEFACET ViT Image and Video Inference"
    )

    input_group = parser.add_mutually_exclusive_group(
        required=True
    )

    input_group.add_argument(
        "--image",
        type=str,
        help="Path to an image.",
    )

    input_group.add_argument(
        "--video",
        type=str,
        help="Path to a video.",
    )

    parser.add_argument(
        "--checkpoint",
        "--weights",
        dest="checkpoint",
        type=str,
        default=None,
        help="Path to the trained ViT checkpoint.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Inference device.",
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=10,
        help="Analyze every Nth video frame.",
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of sampled video frames to analyze.",
    )

    parser.add_argument(
        "--no-visualization",
        action="store_true",
        help="Disable image visualization.",
    )

    parser.add_argument(
        "--save-frame-analyses",
        action="store_true",
        help="Include individual frame results in video JSON.",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory for generated outputs.",
    )

    args = parser.parse_args()

    try:

        inference = ViTInference(
            checkpoint_path=args.checkpoint,
            device=args.device,
            output_dir=args.output_dir,
        )

        if args.image:

            result = inference.predict_image(
                image_path=args.image,
                save_visualization=not args.no_visualization,
            )

        else:

            result = inference.predict_video(
                video_path=args.video,
                sample_rate=args.sample_rate,
                max_frames=args.max_frames,
                save_frame_analyses=args.save_frame_analyses,
            )

        print("\n" + "=" * 60)
        print("VIT INFERENCE RESULT")
        print("=" * 60)

        print(
            json.dumps(
                result,
                indent=4,
                allow_nan=False,
            )
        )

        print("=" * 60)

    except Exception as error:

        print(
            json.dumps(
                {
                    "model": "ViT",
                    "status": "failed",
                    "error": str(error),
                },
                indent=4,
            )
        )

        sys.exit(1)


if __name__ == "__main__":
    main()
