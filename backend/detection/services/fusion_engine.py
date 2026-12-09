# backend/detection/services/fusion_engine.py

from .media_router import validate_media_file

from .prediction_service import prediction_service

from .image_fusion import fuse_image_predictions

from .video_fusion import fuse_video_predictions


def run_detection(file_path):
    """
    Execute the complete FALSEFACET detection pipeline.

    Images:
        CNN + ViT + EfficientNet

    Videos:
        CNN + ViT + + EfficientNet + rPPG
    """

    # -----------------------------------------------------
    # 1. VALIDATE MEDIA
    # -----------------------------------------------------

    media_type = validate_media_file(file_path)

    # -----------------------------------------------------
    # 2. RUN MODEL PREDICTIONS
    # -----------------------------------------------------

    prediction_output = prediction_service.predict(
        file_path=file_path,
        media_type=media_type
    )

    model_results = prediction_output["model_results"]

    model_errors = prediction_output["model_errors"]

    cnn_result = model_results["cnn"]

    vit_result = model_results["vit"]

    efficientnet_result = model_results["efficientnet"]

    rppg_result = model_results["rppg"]

    # -----------------------------------------------------
    # 3. FUSION
    # -----------------------------------------------------

    if media_type == "image":

        fusion_result = fuse_image_predictions(
            cnn_result,
            vit_result,
            efficientnet_result
        )

    else:

        fusion_result = fuse_video_predictions(
            cnn_result,
            vit_result,
            efficientnet_result,
            rppg_result
        )

    # -----------------------------------------------------
    # 4. RETURN COMPLETE RESULT
    # -----------------------------------------------------

    return {
        "status": "completed",
        "file_type": media_type,

        "main_prediction": fusion_result["main_prediction"],

        "fake_type": fusion_result["fake_type"],

        "confidence": fusion_result["confidence"],

        "reason": fusion_result["reason"],

        "model_results": model_results,

        "model_errors": model_errors,

        "fusion": fusion_result,
    }