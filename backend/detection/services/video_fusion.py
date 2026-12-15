# backend/detection/services/video_fusion.py

from .image_fusion import safe_float


def fuse_video_predictions(
    cnn_result,
    vit_result,
    efficientnet_result,
    rppg_result
):
    """
    Combine CNN, ViT, and EfficientNet visual predictions.

    CNN:
        General visual REAL/FAKE evidence.

    ViT:
        General visual REAL/FAKE evidence.

    EfficientNet:
        General visual REAL/FAKE evidence.

    rPPG:
        Supporting physiological REAL/FAKE evidence.
        It does not independently determine the final prediction.

    Final decision:
        Combined REAL > Combined FAKE = REAL
        Combined FAKE > Combined REAL = FAKE
        Equal probabilities = INCONCLUSIVE
    """

    # -----------------------------------------------------
    # 1. EXTRACT VISUAL MODEL PROBABILITIES
    # -----------------------------------------------------

    cnn_fake = safe_float(
        cnn_result.get("fake_ratio")
    ) if cnn_result else None

    vit_fake = safe_float(
        vit_result.get("fake_probability")
    ) if vit_result else None

    efficientnet_fake = safe_float(
        efficientnet_result.get("fake_probability")
    ) if efficientnet_result else None

    # -----------------------------------------------------
    # 2. EXTRACT rPPG SUPPORTING PROBABILITY
    # -----------------------------------------------------

    rppg_fake = safe_float(
        rppg_result.get("fake_probability")
    ) if rppg_result else None

    rppg_available = (
        rppg_result is not None
        and rppg_result.get("status") == "completed"
        and rppg_fake is not None
    )

    # -----------------------------------------------------
    # 3. CHECK VISUAL MODEL AVAILABILITY
    # -----------------------------------------------------

    model_scores = {}

    if cnn_fake is not None:
        model_scores["CNN"] = cnn_fake

    if vit_fake is not None:
        model_scores["ViT"] = vit_fake

    if efficientnet_fake is not None:
        model_scores["EfficientNet"] = efficientnet_fake

    # All three visual models are required.
    if len(model_scores) < 3:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "combined_fake_probability": None,
            "combined_real_probability": None,
            "model_probabilities": model_scores,
            "reason": (
                "All three visual models (CNN, ViT, and EfficientNet) "
                "must provide valid predictions for video fusion."
            ),
            "rppg_support": rppg_result,
            "rppg_status": (
                "completed" if rppg_available
                else "unavailable"
            ),
        }

    # -----------------------------------------------------
    # 4. CALCULATE COMBINED VISUAL PROBABILITIES
    # -----------------------------------------------------

    combined_fake = (
        cnn_fake
        + vit_fake
        + efficientnet_fake
    ) / 3

    combined_real = 1.0 - combined_fake

    # -----------------------------------------------------
    # 5. DETERMINE MAIN PREDICTION
    # -----------------------------------------------------

    if combined_real > combined_fake:

        main_prediction = "real"
        confidence = combined_real * 100

        reason = (
            "The combined REAL probability is higher than "
            "the combined FAKE probability."
        )

    elif combined_fake > combined_real:

        main_prediction = "fake"
        confidence = combined_fake * 100

        reason = (
            "The combined FAKE probability is higher than "
            "the combined REAL probability."
        )

    else:

        main_prediction = "inconclusive"
        confidence = None

        reason = (
            "The combined REAL and FAKE probabilities are equal."
        )

    # -----------------------------------------------------
    # 6. DETERMINE FAKE SUBTYPE
    # -----------------------------------------------------

    # General REAL/FAKE probabilities cannot reliably identify
    # whether the content is face-swapped or AI-generated.

    fake_type = None

    # -----------------------------------------------------
    # 7. INCLUDE rPPG SUPPORTING EVIDENCE
    # -----------------------------------------------------

    if rppg_available:

        rppg_support = {
            "status": "completed",
            "fake_probability": rppg_fake * 100,
            "real_probability": (
                1.0 - rppg_fake
            ) * 100,
            "prediction": rppg_result.get("prediction"),
        }

    else:

        rppg_support = {
            "status": "unavailable",
            "reason": (
                rppg_result.get("reason", "rPPG prediction unavailable.")
                if rppg_result
                else "No rPPG result was provided."
            ),
        }

    # -----------------------------------------------------
    # 8. RETURN FINAL VIDEO FUSION RESULT
    # -----------------------------------------------------

    return {
        "main_prediction": main_prediction,
        "fake_type": fake_type,
        "confidence": confidence,

        "combined_fake_probability": combined_fake * 100,
        "combined_real_probability": combined_real * 100,

        "model_probabilities": {
            "CNN": cnn_fake * 100,
            "ViT": vit_fake * 100,
            "EfficientNet": efficientnet_fake * 100,
        },

        "reason": reason,

        "rppg_support": rppg_support,
        "rppg_status": (
            "completed" if rppg_available
            else "unavailable"
        ),
    }
