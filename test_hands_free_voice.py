import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
if PROJECT_ROOT.name == "tests":
    PROJECT_ROOT = PROJECT_ROOT.parent


class HandsFreeVoiceTests(unittest.TestCase):
    def test_manual_voice_controls_removed_from_page(self):
        source = (PROJECT_ROOT / "kpp.py").read_text(encoding="utf-8")
        self.assertNotIn("Start recording", source)
        self.assertNotIn("Stop recording", source)
        self.assertNotIn("Submit voice question", source)
        self.assertIn("session_toggle", source)
        self.assertIn("recording_complete", source)

    def test_native_manual_recorder_removed(self):
        source = (PROJECT_ROOT / "kpp.py").read_text(encoding="utf-8")
        self.assertNotIn("mic_recorder(", source)
        self.assertNotIn("st.audio_input(", source)
        self.assertIn("getUserMedia", source)

    def test_vad_configuration(self):
        source = (PROJECT_ROOT / "kpp.py").read_text(encoding="utf-8")
        self.assertIn("const silenceRequiredFrames = 18", source)
        self.assertIn("const maxDurationSeconds = 30", source)
        self.assertIn("setTriggerValue(\"recording_complete\"", source)


if __name__ == "__main__":
    unittest.main()
