import unittest

from voice_utils import (
    audio_fingerprint,
    detect_spoken_language,
    recognize_speech,
    validate_recorded_audio,
)


class VoiceUtilsTests(unittest.TestCase):
    def test_language_detection_telugu(self):
        self.assertEqual(
            detect_spoken_language(
                "మిరప పంటలో తామర పురుగుల లక్షణాలు ఏమిటి?"
            ),
            "Telugu",
        )

    def test_language_detection_hindi(self):
        self.assertEqual(
            detect_spoken_language(
                "मिर्च में पत्तियां क्यों मुड़ रही हैं"
            ),
            "Hindi",
        )

    def test_language_detection_english(self):
        self.assertEqual(
            detect_spoken_language(
                "What are the symptoms of broad mite in chilli?"
            ),
            "English",
        )

    def test_language_detection_roman_telugu(self):
        self.assertEqual(
            detect_spoken_language(
                "Mirap pantalo lakshanalu emiti"
            ),
            "Roman Telugu",
        )

    def test_empty_audio_is_rejected(self):
        with self.assertRaises(ValueError):
            recognize_speech(None)

    def test_audio_fingerprint_is_stable(self):
        first = audio_fingerprint(b"test-audio")
        second = audio_fingerprint(b"test-audio")
        self.assertEqual(first, second)

    def test_empty_recording_validation(self):
        with self.assertRaises(ValueError):
            validate_recorded_audio(b"")


if __name__ == "__main__":
    unittest.main()
