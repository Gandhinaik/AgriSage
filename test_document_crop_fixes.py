import unittest
import hashlib
from pathlib import Path
from PIL import Image

from crop_assets import get_crop_image, normalize_crop_name, split_crop_names
from document_utils import find_document, list_indexed_documents


class DocumentCropFixTests(unittest.TestCase):
    def test_document_with_spaces_resolves(self):
        path = find_document("VegetableCropsenglish_ 3.pdf")
        self.assertIsNotNone(path)
        self.assertTrue(path.is_file())

    def test_missing_document_is_not_reported_as_openable(self):
        path = find_document("definitely_missing.pdf")
        self.assertIsNone(path)

    def test_indexed_documents_only_include_resolved_files(self):
        documents = list_indexed_documents([
            {"source_name": "VegetableCropsenglish_ 3.pdf"},
            {"source_name": "missing.pdf"},
        ])
        first = next(item for item in documents if item["name"] == "VegetableCropsenglish_ 3.pdf")
        second = next(item for item in documents if item["name"] == "missing.pdf")
        self.assertIsNotNone(first["path"])
        self.assertIsNone(second["path"])

    def test_crop_names_are_split_and_normalized(self):
        self.assertEqual(split_crop_names("Tomato, Brinjal"), ["Brinjal", "Tomato"])
        self.assertEqual(normalize_crop_name("Ground Nut"), "ground_nut")
        self.assertEqual(normalize_crop_name("Eggplant"), "eggplant")
        self.assertEqual(normalize_crop_name("Finger Millet"), "finger_millet")

    def test_specific_crop_images_are_mapped(self):
        crops = (
            "Tomato", "Chilli", "Coconut", "Rice", "Wheat", "Cotton", "Maize",
            "Banana", "Mango", "Groundnut", "Onion", "Potato", "Brinjal",
            "Ginger", "Turmeric", "Coffee", "Guava", "Tea", "Pomegranate",
            "Sunflower", "Garlic", "Sugarcane", "Millet", "Ragi",
        )
        for crop_name in crops:
            image = get_crop_image(crop_name)
            self.assertIsNotNone(image)
            self.assertTrue(image.is_file())
            self.assertTrue(image.suffix.lower() in (".jpg", ".jpeg"))
            if crop_name.lower() in ("tomato", "chilli", "coconut", "rice", "wheat", "cotton", "maize", "banana", "mango", "groundnut", "onion", "potato"):
                self.assertIn(crop_name.lower(), image.name.lower())

    def test_crop_images_are_not_duplicate_files(self):
        crops = (
            "Tomato", "Chilli", "Coconut", "Rice", "Wheat", "Cotton", "Maize",
            "Banana", "Mango", "Groundnut", "Onion", "Potato", "Brinjal",
            "Ginger", "Turmeric", "Coffee", "Guava", "Tea", "Pomegranate",
            "Sunflower", "Garlic", "Sugarcane", "Millet", "Ragi",
        )
        hashes = {}
        for crop_name in crops:
            image = get_crop_image(crop_name)
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes:
                self.fail(f"{crop_name} duplicates {hashes[digest]}")
            hashes[digest] = crop_name

    def test_all_organized_crop_images_open(self):
        image_dir = Path(__file__).resolve().parent / "assets" / "images" / "crops"
        for image_path in image_dir.glob("*.jpg"):
            with Image.open(image_path) as image:
                image.verify()

    def test_verified_subject_images_open(self):
        pest_dir = Path(__file__).resolve().parent / "assets" / "images" / "pests"
        disease_dir = Path(__file__).resolve().parent / "assets" / "images" / "diseases"
        for image_dir in (pest_dir, disease_dir):
            for image_path in image_dir.glob("*.jpg"):
                with Image.open(image_path) as image:
                    image.verify()


if __name__ == "__main__":
    unittest.main()
