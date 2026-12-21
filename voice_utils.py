import hashlib
import io
import os
import re
import tempfile
import logging
import wave


logger = logging.getLogger("agrisage.voice")


LANGUAGE_LOCALES = {
    "English": "en-IN",
    "Telugu": "te-IN",
    "Hindi": "hi-IN",
    "Roman Telugu": "te-IN",
}


def _get_audio_bytes(audio):
    if isinstance(audio, bytes):
        return audio

    if isinstance(audio, dict):
        for key in ("bytes", "blob", "data"):
            value = audio.get(key)
            if isinstance(value, bytes):
                return value

    return None


def audio_fingerprint(audio):
    audio_bytes = _get_audio_bytes(audio)
    if not audio_bytes:
        return None
    return hashlib.sha256(audio_bytes).hexdigest()


def get_audio_duration_seconds(audio):
    audio_bytes = _get_audio_bytes(audio)
    if not audio_bytes:
        return None
    try:
        with io.BytesIO(audio_bytes) as buffer:
            with wave.open(buffer, "rb") as wav_file:
                frames = wav_file.getnframes()
                frame_rate = wav_file.getframerate()
                if frame_rate <= 0:
                    return None
                return frames / float(frame_rate)
    except (wave.Error, EOFError, OSError):
        return None


def validate_recorded_audio(audio):
    audio_bytes = _get_audio_bytes(audio)
    if not audio_bytes:
        raise ValueError("No audio was recorded. Please record your question again.")
    if len(audio_bytes) < 44:
        raise ValueError("The recording was empty or incomplete. Please try again.")
    duration = get_audio_duration_seconds(audio_bytes)
    if duration is not None and duration < 0.15:
        raise ValueError("The recording is too short. Speak for at least one second.")
    return audio_bytes


def detect_spoken_language(text):
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "Telugu"
    if re.search(r"[\u0900-\u097F]", text):
        return "Hindi"

    roman_telugu_markers = (
        r"\b(mirap|miriyalu|panta|pantalo|lakshanalu|lakshanam|"
        r"emiti|ela|elaanti|enduku|endela|purugu|purugulu|"
        r"tegulu|tegalu|tella|vyras|vyadhi|samasyalu|nivarana|"
        r"nivarinch|jarugutundi|jarigin|cheyali|unnayi|undi|"
        r"miryap|miryala|raithu)\b"
    )
    if re.search(roman_telugu_markers, text, re.IGNORECASE):
        return "Roman Telugu"

    return "English"


def recognize_speech(audio, language="Auto detect"):
    try:
        import speech_recognition as sr
    except ImportError as error:
        raise RuntimeError(
            "Speech recognition dependency is missing. "
            "Install SpeechRecognition."
        ) from error

    audio_bytes = validate_recorded_audio(audio)

    try:
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True

        suffix = ".wav"
        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False,
        ) as audio_file:
            audio_file.write(audio_bytes)
            temp_path = audio_file.name

        try:
            with sr.AudioFile(temp_path) as source:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
                recorded_audio = recognizer.record(source)
        finally:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
    except Exception as error:
        raise ValueError(
            "The recorded audio could not be read. "
            "Record a short WAV sample in a quiet place and try again."
        ) from error

    if language == "Auto detect":
        candidate_locales = ["te-IN", "hi-IN", "en-IN"]
    else:
        candidate_locales = [LANGUAGE_LOCALES.get(language, "en-IN")]

    best_result = None
    best_score = -1.0

    for locale in candidate_locales:
        try:
            candidates = recognizer.recognize_google(
                recorded_audio,
                language=locale,
                show_all=True,
            )

            alternatives = (
                candidates.get("alternative", [])
                if isinstance(candidates, dict)
                else []
            )

            for alternative in alternatives:
                transcript = str(alternative.get("transcript", "")).strip()
                if not transcript:
                    continue

                confidence = float(alternative.get("confidence", 0.0) or 0.0)
                locale_bonus = 0.0
                script_language = detect_spoken_language(transcript)
                locale_language = {
                    "te-IN": "Telugu",
                    "hi-IN": "Hindi",
                    "en-IN": "English",
                }.get(locale)
                if script_language == locale_language:
                    locale_bonus = 0.08

                score = confidence + locale_bonus
                if score > best_score:
                    best_score = score
                    best_result = (transcript, script_language)

        except sr.UnknownValueError:
            continue
        except sr.RequestError as error:
            raise RuntimeError(
                "Speech recognition service is unavailable. "
                "Check the internet connection and try again."
            ) from error

    if not best_result:
        logger.warning(
            "Speech recognition could not understand a valid recording.",
        )
        raise ValueError(
            "Speech could not be understood clearly. "
            "Move closer to the microphone, reduce background noise, "
            "and speak again."
        )

    return best_result


def text_to_speech(answer_text, language="English"):
    try:
        from gtts import gTTS
    except ImportError as error:
        raise RuntimeError(
            "Text-to-speech dependency is missing. Install gTTS."
        ) from error

    plain_text = re.sub(r"```.*?```", "", answer_text, flags=re.DOTALL)
    plain_text = re.sub(r"\[S\d+\]", "", plain_text)
    plain_text = re.sub(r"[*_#>`]", "", plain_text)
    plain_text = re.sub(r"\n{2,}", "\n", plain_text).strip()

    if not plain_text:
        raise ValueError("There is no answer text to read.")

    language_code = LANGUAGE_LOCALES.get(language, "en-IN").split("-")[0]

    try:
        speech = gTTS(text=plain_text, lang=language_code, slow=False)
        buffer = io.BytesIO()
        speech.write_to_fp(buffer)
        return buffer.getvalue()
    except Exception as error:
        raise RuntimeError(
            "Audio could not be generated. "
            "Please try text-to-speech again."
        ) from error
