import re
import hashlib
from pathlib import Path
from PIL import Image, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
CROP_ASSETS_DIR = PROJECT_DIR / "assets" / "images" / "crops"
LEGACY_CROP_ASSETS_DIR = PROJECT_DIR / "assets" / "crops"
DEFAULT_CROP_IMAGE = PROJECT_DIR / "assets" / "images" / "general" / "default_crop.jpg"

CROP_IMAGES = {
    "banana": "banana.jpg",
    "brinjal": "brinjal.jpg",
    "eggplant": "brinjal.jpg",
    "chilli": "chilli.jpg",
    "pepper": "chilli.jpg",
    "capsicum": "chilli.jpg",
    "coconut": "coconut.jpg",
    "coffee": "coffee.jpg",
    "cotton": "cotton.jpg",
    "garlic": "garlic.jpg",
    "ginger": "ginger.jpg",
    "groundnut": "groundnut.jpg",
    "peanut": "groundnut.jpg",
    "guava": "guava.jpg",
    "maize": "maize.jpg",
    "corn": "maize.jpg",
    "mango": "mango.jpg",
    "millet": "millet.jpg",
    "onion": "onion.jpg",
    "pomegranate": "pomegranate.jpg",
    "potato": "potato.jpg",
    "ragi": "ragi.jpg",
    "finger_millet": "ragi.jpg",
    "rice": "rice.jpg",
    "paddy": "rice.jpg",
    "sugarcane": "sugarcane.jpg",
    "sunflower": "sunflower.jpg",
    "tea": "tea.jpg",
    "tomato": "tomato.jpg",
    "turmeric": "turmeric.jpg",
    "wheat": "wheat.jpg",
}


def normalize_crop_name(crop_name):
    normalized = re.sub(r"[^a-z0-9]+", "_", str(crop_name).strip().lower())
    return normalized.strip("_")


def split_crop_names(crop_name):
    if not crop_name:
        return []
    parts = re.split(r"\s*[,&;/]\s*|\s+and\s+", str(crop_name), flags=re.IGNORECASE)
    return sorted({
        part.strip().title()
        for part in parts
        if part.strip() and part.strip().lower() not in ("unknown", "none", "n/a")
    })


def get_crop_image(crop_name):
    normalized = normalize_crop_name(crop_name)
    filename = CROP_IMAGES.get(normalized)
    if filename:
        mapped = CROP_ASSETS_DIR / filename
        if mapped.is_file():
            try:
                with Image.open(mapped) as image:
                    image.verify()
                return mapped
            except (UnidentifiedImageError, OSError):
                print(f"[AgriSage] Invalid crop image: {mapped}")
        legacy_mapped = LEGACY_CROP_ASSETS_DIR / filename
        if legacy_mapped.is_file():
            try:
                with Image.open(legacy_mapped) as image:
                    image.verify()
                return legacy_mapped
            except (UnidentifiedImageError, OSError):
                print(f"[AgriSage] Invalid legacy crop image: {legacy_mapped}")
        print(f"[AgriSage] Missing crop image mapping target: {mapped}")
    if DEFAULT_CROP_IMAGE.is_file():
        return DEFAULT_CROP_IMAGE
    print(f"[AgriSage] Missing default crop image: {DEFAULT_CROP_IMAGE}")
    return None
