# backend/detection/views.py

import logging

from django.shortcuts import get_object_or_404

from rest_framework import generics, status
from rest_framework.decorators import api_view
from rest_framework.parsers import MultiPartParser, FormParser
from rest_framework.response import Response

from .models import DetectionRecord

from .serializers import (
    DetectionRecordSerializer,
    DetectionUploadSerializer,
)

from .services.fusion_engine import run_detection
from .services.result_formatter import format_detection_result


logger = logging.getLogger(__name__)


# ==========================================================
# 1. UPLOAD IMAGE OR VIDEO AND RUN DETECTION
# ==========================================================

class DetectionUploadView(generics.CreateAPIView):

    serializer_class = DetectionUploadSerializer

    parser_classes = [
        MultiPartParser,
        FormParser,
    ]

    def create(self, request, *args, **kwargs):

        serializer = self.get_serializer(data=request.data)

        serializer.is_valid(raise_exception=True)

        # --------------------------------------------------
        # SAVE UPLOADED FILE
        # --------------------------------------------------

        detection = serializer.save()

        # --------------------------------------------------
        # UPDATE STATUS
        # --------------------------------------------------

        detection.status = DetectionRecord.PROCESSING
        detection.save(update_fields=["status", "updated_at"])

        try:

            logger.info(
                "Starting detection for: %s",
                detection.file_name
            )

            # ----------------------------------------------
            # RUN FUSION ENGINE
            # ----------------------------------------------

            raw_result = run_detection(
                detection.uploaded_file.path
            )

            # ----------------------------------------------
            # FORMAT RESULT
            # ----------------------------------------------

            result = format_detection_result(raw_result)

            # ----------------------------------------------
            # SAVE MODEL RESULTS
            # ----------------------------------------------

            detection.cnn_score = result["cnn_score"]
            detection.vit_score = result["vit_score"]
            detection.efficientnet = result["efficientnet_score"]
            detection.rppg_score = result["rppg_score"]

            detection.main_prediction = result["main_prediction"]
            detection.fake_type = result["fake_type"]
            detection.confidence = result["confidence"]

            detection.model_results = {
                "cnn": result["model_results"].get("cnn"),
                "vit": result["model_results"].get("vit"),
                "efficientnet": result["model_results"].get("efficientnet"),
                "rppg": result["model_results"].get("rppg"),
                "model_errors": result["model_errors"],
                "fusion": result["fusion"],
                "reason": result["reason"],
            }

            detection.status = DetectionRecord.COMPLETED
            detection.error_message = None

            detection.save()

            logger.info(
                "Detection completed: %s",
                detection.main_prediction
            )

            # ----------------------------------------------
            # RETURN RESPONSE
            # ----------------------------------------------

            response_serializer = DetectionRecordSerializer(
                detection
            )

            return Response(
                {
                    "message": "Detection completed successfully.",
                    "detection": response_serializer.data,
                },
                status=status.HTTP_200_OK
            )

        except Exception as error:

            logger.exception(
                "Detection failed for %s",
                detection.file_name
            )

            detection.status = DetectionRecord.FAILED
            detection.error_message = str(error)

            detection.save()

            response_serializer = DetectionRecordSerializer(
                detection
            )

            return Response(
                {
                    "message": "Detection processing failed.",
                    "error": str(error),
                    "detection": response_serializer.data,
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


# ==========================================================
# 2. GET ALL DETECTION RECORDS
# ==========================================================

@api_view(["GET"])
def detection_list(request):

    detections = DetectionRecord.objects.all()

    serializer = DetectionRecordSerializer(
        detections,
        many=True
    )

    return Response(
        {
            "count": detections.count(),
            "results": serializer.data,
        },
        status=status.HTTP_200_OK
    )


# ==========================================================
# 3. GET A SPECIFIC DETECTION RESULT
# ==========================================================

@api_view(["GET"])
def detection_detail(request, pk):

    detection = get_object_or_404(
        DetectionRecord,
        pk=pk
    )

    serializer = DetectionRecordSerializer(detection)

    return Response(
        serializer.data,
        status=status.HTTP_200_OK
    )


# ==========================================================
# 4. DELETE A DETECTION RECORD
# ==========================================================

@api_view(["DELETE"])
def delete_detection(request, pk):

    detection = get_object_or_404(
        DetectionRecord,
        pk=pk
    )

    detection.delete()

    return Response(
        {
            "message": "Detection record deleted successfully."
        },
        status=status.HTTP_200_OK
    )