# backend/detection/services/result_formatter.py


def get_fake_score(result, key):
    """
    Extract a model fake probability as a percentage.
    """

    if not isinstance(result, dict):
        return None

    value = result.get(key)

    if value is None:
        return None

    try:
        value = float(value)

        if not 0 <= value <= 1:
            return None

        return round(value * 100, 2)

    except (TypeError, ValueError):

        return None


def format_detection_result(result):
    """
    Prepare detection output for database storage.
    """

    model_results = result.get(
        "model_results",
        {}
    )

    fusion_result = result.get(
        "fusion",
        {}
    )

    cnn_result = model_results.get("cnn")

    vit_result = model_results.get("vit")

    efficientnet_result = model_results.get("efficientnet")

    rppg_result = model_results.get("rppg")

    return {

        # ---------------------------------------------
        # FINAL DETECTION INFORMATION
        # ---------------------------------------------

        "status": result.get("status"),

        "file_type": result.get("file_type"),

        "main_prediction": result.get("main_prediction"),

        "fake_type": result.get("fake_type"),

        "confidence": result.get("confidence"),

        # ---------------------------------------------
        # INDIVIDUAL MODEL SCORES
        # ---------------------------------------------

        "cnn_score": get_fake_score(
            cnn_result,
            "fake_ratio"
        ),

        "vit_score": get_fake_score(
            vit_result,
            "fake_probability"
        ),

        "efficientnet_score": get_fake_score(
            efficientnet_result,
            "fake_probability"
        ),

        "rppg_score": get_fake_score(
            rppg_result,
            "fake_probability"
        ),

        # ---------------------------------------------
        # COMBINED FUSION PROBABILITIES
        # ---------------------------------------------

        "combined_fake_probability": fusion_result.get(
            "combined_fake_probability"
        ),

        "combined_real_probability": fusion_result.get(
            "combined_real_probability"
        ),

        # ---------------------------------------------
        # MODEL RESULTS AND ERRORS
        # ---------------------------------------------

        "model_results": model_results,

        "model_errors": result.get(
            "model_errors",
            {}
        ),

        # ---------------------------------------------
        # FUSION INFORMATION
        # ---------------------------------------------

        "fusion": fusion_result,

        "reason": result.get("reason"),
    }