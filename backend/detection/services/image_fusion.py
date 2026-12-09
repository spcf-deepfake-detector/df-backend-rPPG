# backend/detection/services/image_fusion.py


def safe_float(value):
    try:
        if value is None:
            return None

        value = float(value)

        if not 0 <= value <= 1:
            return None

        return value

    except (TypeError, ValueError):
        return None


def fuse_image_predictions(
    cnn_result,
    vit_result,
    efficientnet_result=None
):
    """
    Combine CNN, ViT, and EfficientNet image predictions.

    CNN:
        Face-swap evidence.

    ViT:
        AI-generated image evidence.

    EfficientNet:
        General REAL/FAKE visual evidence.

    Uses probability averaging as an initial fusion strategy.
    This is not yet a statistically calibrated classifier.
    """

    # -----------------------------------------------------
    # GET MODEL PROBABILITIES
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
    # COLLECT AVAILABLE MODELS
    # -----------------------------------------------------

    model_scores = {}

    if cnn_fake is not None:
        model_scores["CNN"] = cnn_fake

    if vit_fake is not None:
        model_scores["ViT"] = vit_fake

    if efficientnet_fake is not None:
        model_scores["EfficientNet"] = efficientnet_fake

    available_models = len(model_scores)

    # -----------------------------------------------------
    # CHECK MODEL AVAILABILITY
    # -----------------------------------------------------

    if available_models < 2:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "combined_fake_probability": None,
            "model_probabilities": model_scores,
            "reason": (
                "At least two visual models are required "
                "for image fusion."
            ),
        }

    # -----------------------------------------------------
    # CALCULATE COMBINED FAKE PROBABILITY
    # -----------------------------------------------------

    combined_fake = (
        sum(model_scores.values()) / available_models
    )

    combined_real = 1 - combined_fake

    # -----------------------------------------------------
    # FINAL PREDICTION
    # -----------------------------------------------------

    if combined_fake >= 0.70:

        main_prediction = "fake"

        confidence = combined_fake * 100

        reason = (
            "Combined visual model evidence indicates fake content."
        )

    elif combined_fake <= 0.30:

        main_prediction = "real"

        confidence = combined_real * 100

        reason = (
            "Combined visual model evidence indicates real content."
        )

    else:

        main_prediction = "inconclusive"

        confidence = None

        reason = (
            "Visual models produced uncertain or conflicting evidence."
        )

    # -----------------------------------------------------
    # DETERMINE FAKE SUBTYPE
    # -----------------------------------------------------

    fake_type = None

    if main_prediction == "fake":

        subtype_scores = {}

        if cnn_fake is not None:
            subtype_scores["face_swapped"] = cnn_fake

        if vit_fake is not None:
            subtype_scores["ai_generated"] = vit_fake

        # EfficientNet does not determine the subtype.
        if subtype_scores:

            strongest_subtype = max(
                subtype_scores,
                key=subtype_scores.get
            )

            if subtype_scores[strongest_subtype] >= 0.50:
                fake_type = strongest_subtype

    # -----------------------------------------------------
    # RETURN FINAL RESULT
    # -----------------------------------------------------

    return {
        "main_prediction": main_prediction,
        "fake_type": fake_type,
        "confidence": confidence,

        "combined_fake_probability": combined_fake * 100,
        "combined_real_probability": combined_real * 100,

        "model_probabilities": model_scores,

        "reason": reason,
    }