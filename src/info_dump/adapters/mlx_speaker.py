import logging
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.utils import load_model

from info_dump.ports import GenerateAudioResponse, SpeakResponse

logger = logging.getLogger(__name__)

_model = None
_player: AudioPlayer | None = None
_SAMPLE_RATE = 24000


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


class MLXSpeaker:
    """Kokoro TTS speaker using mlx-audio."""

    def speak(self, text: str, voice: str) -> SpeakResponse:
        """Speak text aloud. Blocks until playback completes.

        Args:
            text: The text to speak.
            voice: Voice ID, can be comma-separated for blending (e.g., 'af_nicole,am_puck').

        Returns:
            SpeakResponse with success status and actual audio duration.
        """
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = f.name

        result = self.generate_audio(text, voice, temp_path)

        if result.duration_seconds == 0:
            return SpeakResponse(success=False, duration_seconds=0.0)

        player = _get_player(result.sample_rate)
        audio_data, _ = sf.read(temp_path)
        player.queue_audio(audio_data)
        player.wait_for_drain()
        player.stop()

        return SpeakResponse(success=True, duration_seconds=result.duration_seconds)

    def generate_audio(self, text: str, voice: str, output_path: str) -> GenerateAudioResponse:
        """Generate audio and save to a file.

        Args:
            text: The text to convert to speech.
            voice: Voice ID, can be comma-separated for blending.
            output_path: Path to save the .wav file.

        Returns:
            GenerateAudioResponse with file path, duration, and sample rate.
        """
        model = _get_model()
        sample_rate = getattr(model, "sample_rate", _SAMPLE_RATE)

        audio_chunks = []
        for result in model.generate(text=text, voice=voice):
            audio_chunks.append(np.array(result.audio))

        if not audio_chunks:
            return GenerateAudioResponse(
                audio_path=output_path,
                duration_seconds=0.0,
                sample_rate=sample_rate,
            )

        full_audio = np.concatenate(audio_chunks)

        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_file), full_audio, sample_rate)

        return GenerateAudioResponse(
            audio_path=str(output_file.absolute()),
            duration_seconds=len(full_audio) / sample_rate,
            sample_rate=sample_rate,
        )
