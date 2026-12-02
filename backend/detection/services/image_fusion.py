#image_fusion.py

# backend/detection/services/image_fusion.py


def safe_float(value):

    try:

        if value is None:
            return None

        return float(value)

    except (TypeError, ValueError):

        return None


def fuse_image_predictions(cnn_result, vit_result):
    """
    Combine CNN and ViT image predictions.

    CNN:
        Face-swap evidence.

    ViT:
        AI-generated image evidence.

    This is an initial rule-based fusion strategy,
    not a statistically calibrated classifier.
    """

    cnn_fake = safe_float(
        cnn_result.get("fake_ratio")
    ) if cnn_result else None

    vit_fake = safe_float(
        vit_result.get("fake_probability")
    ) if vit_result else None

    cnn_available = cnn_fake is not None

    vit_available = vit_fake is not None

    # -----------------------------------------------------
    # CHECK MODEL AVAILABILITY
    # -----------------------------------------------------

    if not cnn_available and not vit_available:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": "Both CNN and ViT predictions are unavailable.",
        }

    # -----------------------------------------------------
    # CNN ONLY
    # -----------------------------------------------------

    if cnn_available and not vit_available:

        if cnn_fake >= 0.5:

            return {
                "main_prediction": "fake",
                "fake_type": "face_swapped",
                "confidence": cnn_fake * 100,
                "reason": "CNN detected face-swap evidence. ViT was unavailable.",
            }

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": "CNN did not detect a face swap, but ViT was unavailable.",
        }

    # -----------------------------------------------------
    # VIT ONLY
    # -----------------------------------------------------

    if vit_available and not cnn_available:

        if vit_fake >= 0.5:

            return {
                "main_prediction": "fake",
                "fake_type": "ai_generated",
                "confidence": vit_fake * 100,
                "reason": "ViT detected AI-generated image evidence. CNN was unavailable.",
            }

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "reason": "ViT did not detect AI-generated evidence, but CNN was unavailable.",
        }

    # -----------------------------------------------------
    # BOTH MODELS AVAILABLE
    # -----------------------------------------------------

    cnn_detected = cnn_fake >= 0.5

    vit_detected = vit_fake >= 0.5

    # Both detect fake

    if cnn_detected and vit_detected:

        if cnn_fake >= vit_fake:

            fake_type = "face_swapped"

        else:

            fake_type = "ai_generated"

        return {
            "main_prediction": "fake",
            "fake_type": fake_type,
            "confidence": max(cnn_fake, vit_fake) * 100,
            "reason": "Both CNN and ViT detected fake-content evidence.",
        }

    # CNN detects fake only

    if cnn_detected:

        return {
            "main_prediction": "fake",
            "fake_type": "face_swapped",
            "confidence": cnn_fake * 100,
            "reason": "CNN detected face-swap evidence while ViT predicted real.",
        }

    # ViT detects fake only

    if vit_detected:

        return {
            "main_prediction": "fake",
            "fake_type": "ai_generated",
            "confidence": vit_fake * 100,
            "reason": "ViT detected AI-generated evidence while CNN predicted real.",
        }

    # Both predict real

    return {
        "main_prediction": "real",
        "fake_type": None,
        "confidence": (1 - max(cnn_fake, vit_fake)) * 100,
        "reason": "Both CNN and ViT predicted real.",
    }