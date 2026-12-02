from django.urls import path

from . import views


urlpatterns = [

    path(
        "upload/",
        views.DetectionUploadView.as_view(),
        name="upload_detection"
    ),

    path(
        "",
        views.detection_list,
        name="detection_list"
    ),

    path(
        "<int:pk>/",
        views.detection_detail,
        name="detection_detail"
    ),

    path(
        "<int:pk>/delete/",
        views.delete_detection,
        name="delete_detection"
    ),

]