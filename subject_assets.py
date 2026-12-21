import re
from pathlib import Path
from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_ROOT = PROJECT_DIR / "assets" / "images"
DEFAULT_IMAGE = IMAGE_ROOT / "general" / "default_crop.jpg"

PEST_IMAGES = {
    "thrips": "thrips.jpg",
    "whitefly": "whitefly.jpg",
    "fruit borer": "fruit-borer.jpg",
    "gall midge": "gall-midge.jpg",
    "broad mite": "broad-mite.jpg",
}

DISEASE_IMAGES = {
    "powdery mildew": "powdery-mildew.jpg",
    "fusarium wilt": "fusarium-wilt.jpg",
    "anthracnose": "anthracnose.jpg",
    "leaf curl": "leaf-curl.jpg",
    "damping off": "damping-off.jpg",
    "dieback": "dieback.jpg",
}


def _valid_image(path):
    if not path.is_file():
        return None
    try:
        with Image.open(path) as image:
            image.verify()
        return path
    except (UnidentifiedImageError, OSError):
        print(f"[AgriSage] Invalid subject image: {path}")
        return None


def get_subject_image(subject_text):
    text = re.sub(r"[^a-z0-9]+", " ", str(subject_text).lower())
    for subject, filename in PEST_IMAGES.items():
        if subject in text:
            found = _valid_image(IMAGE_ROOT / "pests" / filename)
            if found:
                return found, "pest"
    for subject, filename in DISEASE_IMAGES.items():
        if subject in text:
            found = _valid_image(IMAGE_ROOT / "diseases" / filename)
            if found:
                return found, "disease"
    return _valid_image(DEFAULT_IMAGE), "placeholder"
