# backend/detection/services/image_fusion.py



def safe_float(value):
    """
    Safely convert a probability into a float.

    Expected range:
        0.0 = 0% FAKE
        1.0 = 100% FAKE

    Returns None if the value is invalid.
    """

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
        Visual REAL/FAKE evidence.

    ViT:
        Visual REAL/FAKE evidence.

    EfficientNet:
        Visual REAL/FAKE evidence.

    All model probabilities must represent FAKE probability.

    Fusion strategy:
        Equal probability averaging.

    Thresholds:
        >= 0.70 = FAKE
        <= 0.30 = REAL
        Between = INCONCLUSIVE
    """

    # -----------------------------------------------------
    # 1. GET MODEL FAKE PROBABILITIES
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
    # 2. COLLECT AVAILABLE MODEL PROBABILITIES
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
    # 3. CHECK MODEL AVAILABILITY
    # -----------------------------------------------------

    # All three visual models are required.

    if available_models < 3:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,
            "combined_fake_probability": None,
            "combined_real_probability": None,

            "model_probabilities": {
                name: score * 100
                for name, score in model_scores.items()
            },

            "reason": (
                "All three visual models (CNN, ViT, and "
                "EfficientNet) must provide valid probabilities "
                "for image fusion."
            ),
        }

    # -----------------------------------------------------
    # 4. CALCULATE COMBINED FAKE PROBABILITY
    # -----------------------------------------------------

    combined_fake = (
        cnn_fake
        + vit_fake
        + efficientnet_fake
    ) / 3

    combined_real = 1.0 - combined_fake

    # -----------------------------------------------------
    # 5. DETERMINE FINAL PREDICTION
    # -----------------------------------------------------

    if combined_fake >= 0.70:

        main_prediction = "fake"

        confidence = combined_fake * 100

        reason = (
            "Combined visual evidence from CNN, ViT, "
            "and EfficientNet indicates fake content."
        )

    elif combined_fake <= 0.30:

        main_prediction = "real"

        confidence = combined_real * 100

        reason = (
            "Combined visual evidence from CNN, ViT, "
            "and EfficientNet indicates real content."
        )

    else:

        main_prediction = "inconclusive"

        confidence = None

        reason = (
            "The combined visual model probabilities are "
            "uncertain or conflicting."
        )

    # -----------------------------------------------------
    # 6. DETERMINE FAKE SUBTYPE
    # -----------------------------------------------------

    # General REAL/FAKE probabilities cannot reliably
    # identify face-swapped or AI-generated content.

    fake_type = None

    # -----------------------------------------------------
    # 7. RETURN FINAL IMAGE FUSION RESULT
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
    }