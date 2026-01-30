import logging
import threading
import time

import mlx.core as mx
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.utils import load_model

from info_dump.ports import SpeakResponse

logger = logging.getLogger(__name__)

_model = None
_player: AudioPlayer | None = None
_SAMPLE_RATE = 24000
_playback_lock = threading.Lock()
_is_speaking = False


def _get_model():
    """Get or create the singleton TTS model."""
    global _model
    if _model is None:
        _model = load_model("prince-canuma/Kokoro-82M")
    return _model


def _get_player(sample_rate: int) -> AudioPlayer:
    """Get or create the singleton AudioPlayer."""
    global _player
    if _player is None:
        _player = AudioPlayer(sample_rate=sample_rate)
    return _player


def _generate_and_play(text: str, voice: str) -> None:
    """Generate audio and play it in the background."""
    global _is_speaking

    try:
        with _playback_lock:
            _is_speaking = True

        model = _get_model()
        sample_rate = getattr(model, "sample_rate", _SAMPLE_RATE)
        player = _get_player(sample_rate)

        for result in model.generate(text=text, voice=voice):
            player.queue_audio(result.audio)

        player.wait_for_drain()
    except Exception as e:
        logger.exception(f"Error in background playback: {e}")
    finally:
        with _playback_lock:
            _is_speaking = False


class MLXSpeaker:
    """Kokoro TTS speaker using mlx-audio."""

    def speak(self, text: str, voice: str) -> SpeakResponse:
        """Speak text aloud. Returns immediately, plays in background.

        Args:
            text: The text to speak.
            voice: Voice ID, can be comma-separated for blending (e.g., 'af_nicole,am_puck').

        Returns:
            SpeakResponse with success status. Duration is estimated from text length.
        """
        # Wait for any current playback to finish
        while True:
            with _playback_lock:
                if not _is_speaking:
                    break
            time.sleep(0.1)

        # Pre-load model to fail fast if there's an issue
        model = _get_model()
        sample_rate = getattr(model, "sample_rate", _SAMPLE_RATE)

        # Pre-create player
        _get_player(sample_rate)

        # Estimate duration (~150 words per minute, ~5 chars per word)
        estimated_duration = len(text) / 5 / 150 * 60

        # Start background generation and playback
        playback_thread = threading.Thread(
            target=_generate_and_play,
            args=(text, voice),
            daemon=True,
        )
        playback_thread.start()

        return SpeakResponse(success=True, duration_seconds=estimated_duration)

    @staticmethod
    def is_speaking() -> bool:
        """Check if audio is currently playing."""
        with _playback_lock:
            return _is_speaking
