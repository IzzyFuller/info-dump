import logging

import mlx.core as mx
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.utils import load_model

from info_dump.ports import SpeakResponse

logger = logging.getLogger(__name__)

_model = None
_SAMPLE_RATE = 24000


def _get_model():
    """Get or create the singleton TTS model."""
    global _model
    if _model is None:
        _model = load_model("prince-canuma/Kokoro-82M")
    return _model


class MLXSpeaker:
    """Kokoro TTS speaker using mlx-audio."""

    def speak(self, text: str, voice: str) -> SpeakResponse:
        """Speak text aloud, blocking until playback completes.

        Args:
            text: The text to speak.
            voice: Voice ID, can be comma-separated for blending (e.g., 'af_nicole,am_puck').

        Returns:
            SpeakResponse with success status and duration.
        """
        model = _get_model()
        sample_rate = getattr(model, "sample_rate", _SAMPLE_RATE)

        player = AudioPlayer(sample_rate=sample_rate)

        audio_chunks: list[mx.array] = []
        try:
            for result in model.generate(text=text, voice=voice):
                player.queue_audio(result.audio)
                audio_chunks.append(result.audio)

            player.wait_for_drain()
        finally:
            player.stop()

        if not audio_chunks:
            return SpeakResponse(success=False, duration_seconds=0.0)

        total_samples = sum(len(chunk) for chunk in audio_chunks)
        duration_seconds = total_samples / sample_rate

        return SpeakResponse(success=True, duration_seconds=duration_seconds)
