#media_router.py
# backend/detection/services/media_router.py

from pathlib import Path


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
}

VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
}


def detect_media_type(file_path):
    """
    Identify uploaded media using its file extension.

    Returns:
        "image" or "video"

    Raises:
        ValueError for unsupported formats.
    """

    extension = Path(file_path).suffix.lower()

    if extension in IMAGE_EXTENSIONS:
        return "image"

    if extension in VIDEO_EXTENSIONS:
        return "video"

    raise ValueError(
        f"Unsupported media format: {extension}"
    )


def validate_media_file(file_path):
    """
    Check whether the file exists and is supported.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Media file does not exist: {file_path}"
        )

    if not path.is_file():
        raise ValueError(
            "The provided path is not a file."
        )

    media_type = detect_media_type(path)

    if path.stat().st_size == 0:
        raise ValueError(
            "Uploaded media file is empty."
        )

    return media_type