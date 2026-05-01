ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/tiff", "image/tif"}
ALLOWED_FORMATS_STR   = "JPG, PNG, TIFF"
MIN_IMAGE_SIZE        = 300
MAX_IMAGE_SIZE        = 8000


class InvalidFileTypeError(ValueError):
    """Raised when file is not JPG, PNG or TIFF. Model trained on RGB only."""
    def __init__(self, content_type: str):
        super().__init__(
            f"Unsupported file type: '{content_type}'. "
            f"Accepted formats: {ALLOWED_FORMATS_STR}. "
            f"All images are processed as 3-channel RGB. "
            f"Multi-spectral or grayscale images are not supported."
        )


class ImageTooSmallError(ValueError):
    """Raised when image is smaller than 300x300. Model needs at least one full patch."""
    def __init__(self, width: int, height: int):
        super().__init__(
            f"Image too small: {width}x{height} pixels. "
            f"Minimum accepted size is {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE} pixels."
        )


class ImageTooLargeError(ValueError):
    """Raised when image exceeds 8000x8000. Too many patches causes memory issues."""
    def __init__(self, width: int, height: int):
        super().__init__(
            f"Image too large: {width}x{height} pixels. "
            f"Maximum accepted size is {MAX_IMAGE_SIZE}x{MAX_IMAGE_SIZE} pixels. "
            f"Please crop or downsample the image before uploading."
        )


class CorruptImageError(ValueError):
    """Raised when file cannot be opened. Catches corrupt files and fake extensions."""
    def __init__(self):
        super().__init__(
            "Could not open file as a valid image. "
            "File may be corrupt or not a real JPG, PNG or TIFF."
        )


class InferenceError(RuntimeError):
    """Raised when model inference fails. Usually GPU/CPU out-of-memory."""
    def __init__(self, detail: str = ""):
        msg = "Model inference failed."
        if detail:
            msg += f" Detail: {detail}"
        msg += " Try a smaller image or restart the service."
        super().__init__(msg)


def validate_image(content_type: str, image):
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise InvalidFileTypeError(content_type)
    w, h = image.size
    if w < MIN_IMAGE_SIZE or h < MIN_IMAGE_SIZE:
        raise ImageTooSmallError(w, h)
    if w > MAX_IMAGE_SIZE or h > MAX_IMAGE_SIZE:
        raise ImageTooLargeError(w, h)