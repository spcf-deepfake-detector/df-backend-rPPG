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


def get_model_prediction(result, fake_probability):
    """
    Determine the individual model prediction.

    Uses the model's explicit prediction when available.
    Otherwise, uses a 0.50 probability threshold.
    """

    if not result or fake_probability is None:
        return None

    # Ignore unsuccessful inference.
    status = result.get("status")

    if status is not None and status != "completed":
        return None

    prediction = str(
        result.get("prediction", "")
    ).upper()

    if prediction in ("FAKE", "REAL"):
        return prediction

    # Fallback classification.
    return "FAKE" if fake_probability >= 0.50 else "REAL"


def fuse_image_predictions(
    cnn_result,
    vit_result,
    efficientnet_result=None
):
    """
    Combine CNN, ViT, and EfficientNet image predictions.

    Fusion strategy:
        2-out-of-3 majority voting.

    Decision:
        2 or 3 FAKE votes = FAKE
        2 or 3 REAL votes = REAL
        Insufficient valid models = INCONCLUSIVE

    Probability averaging:
        Combined probabilities are calculated using
        the arithmetic mean of all three models.

    Confidence:
        Average probability of the winning class among
        models that voted for that class.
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
    # 2. GET INDIVIDUAL MODEL PREDICTIONS
    # -----------------------------------------------------

    cnn_prediction = get_model_prediction(
        cnn_result,
        cnn_fake
    )

    vit_prediction = get_model_prediction(
        vit_result,
        vit_fake
    )

    efficientnet_prediction = get_model_prediction(
        efficientnet_result,
        efficientnet_fake
    )

    model_predictions = {
        "CNN": cnn_prediction,
        "ViT": vit_prediction,
        "EfficientNet": efficientnet_prediction,
    }

    # -----------------------------------------------------
    # 3. COLLECT VALID MODEL RESULTS
    # -----------------------------------------------------

    model_scores = {}

    if cnn_prediction is not None:
        model_scores["CNN"] = cnn_fake

    if vit_prediction is not None:
        model_scores["ViT"] = vit_fake

    if efficientnet_prediction is not None:
        model_scores["EfficientNet"] = efficientnet_fake

    available_models = len(model_scores)

    # -----------------------------------------------------
    # 4. REQUIRE ALL THREE MODELS
    # -----------------------------------------------------

    if available_models < 3:

        return {
            "main_prediction": "inconclusive",
            "fake_type": None,
            "confidence": None,

            "combined_fake_probability": None,
            "combined_real_probability": None,

            "fake_votes": sum(
                1 for p in model_predictions.values()
                if p == "FAKE"
            ),

            "real_votes": sum(
                1 for p in model_predictions.values()
                if p == "REAL"
            ),

            "model_predictions": model_predictions,

            "model_probabilities": {
                name: score * 100
                for name, score in model_scores.items()
            },

            "reason": (
                "All three visual models (CNN, ViT, and "
                "EfficientNet) must complete inference "
                "for majority voting."
            ),
        }

    # -----------------------------------------------------
    # 5. COUNT MODEL VOTES
    # -----------------------------------------------------

    fake_votes = sum(
        1 for prediction in model_predictions.values()
        if prediction == "FAKE"
    )

    real_votes = sum(
        1 for prediction in model_predictions.values()
        if prediction == "REAL"
    )

    # -----------------------------------------------------
    # 6. CALCULATE COMBINED PROBABILITIES
    # -----------------------------------------------------

    # Arithmetic mean:
    #
    # P(fake) = (CNN + ViT + EfficientNet) / 3
    #
    # P(real) = 1 - P(fake)

    combined_fake = (
        cnn_fake
        + vit_fake
        + efficientnet_fake
    ) / 3

    combined_real = 1.0 - combined_fake

    # -----------------------------------------------------
    # 7. DETERMINE FINAL PREDICTION USING MAJORITY VOTING
    # -----------------------------------------------------

    if fake_votes >= 2:

        main_prediction = "fake"

        winning_scores = [
            model_scores[name]
            for name, prediction in model_predictions.items()
            if prediction == "FAKE"
        ]

        # Average fake probabilities of winning models.
        confidence = (
            sum(winning_scores) / len(winning_scores)
        ) * 100

        reason = (
            f"Majority voting indicates FAKE content: "
            f"{fake_votes} models voted FAKE and "
            f"{real_votes} models voted REAL."
        )

    elif real_votes >= 2:

        main_prediction = "real"

        winning_scores = [
            1.0 - model_scores[name]
            for name, prediction in model_predictions.items()
            if prediction == "REAL"
        ]

        # Average real probabilities of winning models.
        confidence = (
            sum(winning_scores) / len(winning_scores)
        ) * 100

        reason = (
            f"Majority voting indicates REAL content: "
            f"{real_votes} models voted REAL and "
            f"{fake_votes} models voted FAKE."
        )

    else:

        main_prediction = "inconclusive"
        confidence = None

        reason = (
            "The visual models did not produce a valid "
            "majority decision."
        )

    # -----------------------------------------------------
    # 8. DETERMINE FAKE SUBTYPE
    # -----------------------------------------------------

    # General REAL/FAKE predictions cannot reliably
    # identify face-swapped or AI-generated content.

    fake_type = None

    # -----------------------------------------------------
    # 9. RETURN FINAL IMAGE FUSION RESULT
    # -----------------------------------------------------

    return {
        "main_prediction": main_prediction,
        "fake_type": fake_type,
        "confidence": confidence,

        "combined_fake_probability": combined_fake * 100,
        "combined_real_probability": combined_real * 100,

        "fake_votes": fake_votes,
        "real_votes": real_votes,

        "model_predictions": model_predictions,

        "model_probabilities": {
            "CNN": cnn_fake * 100,
            "ViT": vit_fake * 100,
            "EfficientNet": efficientnet_fake * 100,
        },

        "reason": reason,
    }
