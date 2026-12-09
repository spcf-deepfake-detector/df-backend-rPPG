#video_fusion.py

# backend/detection/services/video_fusion.py

from .image_fusion import safe_float


def fuse_video_predictions(
    cnn_result,
    vit_result,
    efficientnet_result,
    rppg_result
):
    """
    Combine CNN, ViT, and rPPG video predictions.

    CNN:
        Face-swap evidence.

    ViT:
        AI-generated visual evidence.

    EfficientNet:
        General REAL/FAKE visual evidence.

    rPPG:
        Physiological evidence only.
    """

    cnn_fake = safe_float(
        cnn_result.get("fake_ratio")
    ) if cnn_result else None

    vit_fake = safe_float(
        vit_result.get("fake_probability")
    ) if vit_result else None

    efficientnet_fake = safe_float(
        efficientnet_result.get("fake_probability")
    )  if efficientnet_result else None
    

    rppg_fake = safe_float(
        rppg_result.get("fake_probability")
    ) if rppg_result else None

    rppg_available = (
        rppg_result is not None
        and rppg_result.get("status") == "completed"
        and rppg_fake is not None
    )

    cnn_available = cnn_fake is not None
    vit_available = vit_fake is not None
    efficientnet_available = efficientnet_fake is not None

    # -----------------------------------------------------
    # VISUAL MODEL AVAILABILITY
    # -----------------------------------------------------

    if not cnn_available and not vit_available and not efficientnet_available:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": "CNN and ViT predictions are unavailable.",
            "reason": "CNN, ViT, and EfficientNet predictions are unavailable.",
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # VISUAL DETECTION
    # -----------------------------------------------------

    cnn_detected = (
        cnn_available and cnn_fake >= 0.5
    )

    vit_detected = (
        vit_available and vit_fake >= 0.5
    )

    efficientnet_detected = (
        efficientnet_available and efficientnet_fake >= 0.5
    )
    # -----------------------------------------------------
    # BOTH VISUAL MODELS DETECT FAKE
    # -----------------------------------------------------

    if cnn_detected and vit_detected:

        fake_type = (
            "face_swapped"
            if cnn_fake >= vit_fake
            else "ai_generated"
        )

        return {
            "main_prediction": "fake",
            "fake_type": fake_type,
            "confidence": max(cnn_fake, vit_fake) * 100,
            "reason": "CNN and ViT both detected fake-content evidence.",
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # CNN DETECTS FAKE
    # -----------------------------------------------------

    if cnn_detected:

        return {
            "main_prediction": "fake",
            "fake_type": "face_swapped",
            "confidence": cnn_fake * 100,
            "reason": "CNN detected face-swap evidence.",
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # VIT DETECTS FAKE
    # -----------------------------------------------------

    if vit_detected:

        return {
            "main_prediction": "fake",
            "fake_type": "ai_generated",
            "confidence": vit_fake * 100,
            "reason": "ViT detected AI-generated visual evidence.",
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # EfficientNet DETECTS FAKE
    # -----------------------------------------------------

    if efficientnet_detected:

        return{
            "main_prediction": "fake",
            "fake_type": "unknown",
            "confidence": efficientnet_fake * 100,
            "reason": "EfficientNet detected visual evidence of fake content.",
            "rppg_support":rppg_result,
        }
        
    # -----------------------------------------------------
    # VISUAL MODELS PREDICT REAL
    # -----------------------------------------------------

    if not cnn_available or not vit_available:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": "Only one visual model was available and it predicted real.",
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # rPPG SUPPORTING EVIDENCE
    # -----------------------------------------------------

    if rppg_available and rppg_fake >= 0.5:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": (
                "CNN and ViT predicted real, but rPPG detected "
                "physiological inconsistency. Further review is required."
            ),
            "rppg_support": rppg_result,
        }

    # -----------------------------------------------------
    # ALL AVAILABLE MODELS SUPPORT REAL
    # -----------------------------------------------------

    return {
        "main_prediction": "real",
        "fake_type": None,
        "confidence": (1 - max(cnn_fake, vit_fake)) * 100,
        "reason": "CNN and ViT predicted real.",
        "rppg_support": rppg_result,
    }