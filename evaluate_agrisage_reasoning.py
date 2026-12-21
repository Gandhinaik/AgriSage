import unittest

from agrisage_intent import analyze_intent
from agrisage_diagnosis import build_diagnosis_context
from agrisage_conversation import resolve_conversation_question, remember_context


class AgriSageReasoningEvaluation(unittest.TestCase):
    def test_flower_drop_intent(self):
        intent = analyze_intent(
            "My chilli plants are flowering, but flowers are falling."
        )
        diagnosis = build_diagnosis_context(intent)
        self.assertEqual(intent["crop"], "Chilli")
        self.assertEqual(intent["growth_stage"], "Flowering")
        self.assertIn("Flower", intent["growth_stage"])

    def test_telugu_language_detection_context(self):
        context = {}
        intent = analyze_intent("మిరప పంటలో ఆకులు ముడుచుకుంటున్నాయి")
        remember_context(
            context,
            intent,
            "మిరప పంటలో ఆకులు ముడుచుకుంటున్నాయి",
            "సాధ్యమైన కారణాలను పరిశీలించండి.",
        )
        self.assertEqual(context["language"], "Telugu")

    def test_follow_up_question_uses_existing_crop(self):
        context = {"crop": "Chilli", "growth_stage": "Flowering"}
        resolved = resolve_conversation_question(
            "Are they falling before opening?",
            context,
        )
        self.assertIn("Chilli", resolved)

    def test_auto_language_can_preserve_existing_telugu(self):
        context = {"crop": "Chilli"}
        intent = analyze_intent("మిరప పంటలో ఆకులు ముడుచుకుంటున్నాయి")
        remember_context(
            context,
            intent,
            "మిరప పంటలో ఆకులు ముడుచుకుంటున్నాయి",
            "సాధ్యమైన కారణాలను పరిశీలించండి.",
            "Telugu",
        )
        follow_up = resolve_conversation_question(
            "The leaves are curling downwards.",
            context,
        )
        self.assertIn("Telugu", context["language"])
        self.assertIn("Chilli", follow_up)

    def test_non_pest_fertilizer_question(self):
        intent = analyze_intent(
            "How much nitrogen fertilizer should I apply to rice?"
        )
        self.assertEqual(intent["crop"], "Rice")
        self.assertEqual(intent["intent"], "Fertilizer guidance")


if __name__ == "__main__":
    unittest.main()
