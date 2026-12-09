#prediction_service.py

# backend/detection/services/prediction_service.py

import logging

from pathlib import Path

from detection.inference.cnn_inference import CNNInference
from detection.inference.vit_inference import ViTInference
from detection.inference.efficientnet_inference import EfficientNetInference
from detection.inference.rppg_inference import run_inference


logger = logging.getLogger(__name__)


class PredictionService:
    """
    Runs CNN, ViT, and rPPG inference.

    CNN:
        Images and videos.

    ViT:
        Images and videos.

    EfficientNet:
        Images and videos.

    rPPG:
        Videos only.
    """

    def __init__(self):

        self.cnn = None
        self.vit = None
        self.efficientnet = None

    # =====================================================
    # LOAD CNN
    # =====================================================

    def load_cnn(self):

        if self.cnn is None:

            logger.info("Loading CNN model...")

            self.cnn = CNNInference()

            logger.info("CNN loaded successfully.")

        return self.cnn

    # =====================================================
    # LOAD VIT
    # =====================================================

    def load_vit(self):

        if self.vit is None:

            logger.info("Loading ViT model...")

            self.vit = ViTInference()

            logger.info("ViT loaded successfully.")

        return self.vit


    # =====================================================
    # LOAD EfficientNet
    # =====================================================
    

    def load_efficientnet(self):

        if self.efficientnet is None:

            logger.info("Loading EfficientNet model...")

            self.efficientnet = EfficientNetInference()

            logger.info("EfficientNet loaded successfully.")

        return self.efficientnet

    # =====================================================
    # CNN PREDICTION
    # =====================================================

    def predict_cnn(self, file_path, media_type):

        model = self.load_cnn()

        if media_type == "image":

            return model.predict_image(file_path)

        return model.predict_video(
            file_path,
            sample_rate=10
        )

    # =====================================================
    # VIT PREDICTION
    # =====================================================

    def predict_vit(self, file_path, media_type):

        model = self.load_vit()

        if media_type == "image":

            return model.predict_image(
                file_path,
                save_visualization=False
            )

        return model.predict_video(
            file_path,
            sample_rate=10
        )

    # =====================================================
    # EfficientNet PREDICTION
    # =====================================================

    def predict_efficientnet(self, file_path, media_type):

        model = self.load_efficientnet()

        if media_type == "image":

            return model.predict_image(
                file_path
            )
        return model.predict_video(
            file_path,
            sample_rate=10
        )

    # =====================================================
    # rPPG PREDICTION
    # =====================================================

    def predict_rppg(self, file_path):

        return run_inference(
            video_path=file_path
        )

    # =====================================================
    # RUN ALL REQUIRED MODELS
    # =====================================================

    def predict(self, file_path, media_type):

        file_path = str(Path(file_path))

        results = {
            "cnn": None,
            "vit": None,
            "efficientnet": None,
            "rppg": None,
        }

        errors = {}

        # -------------------------------------------------
        # CNN
        # -------------------------------------------------

        try:

            logger.info("Running CNN inference...")

            results["cnn"] = self.predict_cnn(
                file_path,
                media_type
            )

        except Exception as error:

            logger.exception("CNN inference failed.")

            errors["cnn"] = str(error)

        # -------------------------------------------------
        # ViT
        # -------------------------------------------------

        try:

            logger.info("Running ViT inference...")

            results["vit"] = self.predict_vit(
                file_path,
                media_type
            )

        except Exception as error:

            logger.exception("ViT inference failed.")

            errors["vit"] = str(error)

        # ------------------------------------------------
        # EfficientNet
        # -------------------------------------------------

        try:
            logger.info("Running EfficientNet inference...")

            results["efficientnet"] = self.predict_efficientnet(
                file_path,
                media_type
            )

        except Exception as error:

            logger.exception("EfficientNet inference failed.")

            errors["efficientnet"] = str(error)

        # -------------------------------------------------
        # rPPG - VIDEO ONLY
        # -------------------------------------------------

        if media_type == "video":

            try:

                logger.info("Running rPPG inference...")

                results["rppg"] = self.predict_rppg(
                    file_path
                )

            except Exception as error:

                logger.exception("rPPG inference failed.")

                errors["rppg"] = str(error)

        else:

            results["rppg"] = {
                "status": "not_applicable",
                "prediction": "NOT_APPLICABLE",
            }

        return {
            "model_results": results,
            "model_errors": errors,
        }


# =========================================================
# SHARED SERVICE INSTANCE
# =========================================================

prediction_service = PredictionService()
