from django.contrib import admin
from .models import DetectionRecord


@admin.register(DetectionRecord)
class DetectionRecordAdmin(admin.ModelAdmin):

    list_display = (
        'id',
        'file_name',
        'file_type',
        'main_prediction',
        'fake_type',
        'confidence',
        'status',
        'created_at',
    )

    list_filter = (
        'file_type',
        'main_prediction',
        'fake_type',
        'status',
        'created_at',
    )

    search_fields = (
        'file_name',
        'main_prediction',
        'fake_type',
    )

    readonly_fields = (
        'created_at',
        'updated_at',
    )

    ordering = ('-created_at',)