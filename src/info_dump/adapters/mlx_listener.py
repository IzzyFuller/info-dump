import numpy as np
import sounddevice as sd
import webrtcvad
from mlx_audio.stt.models.whisper import Model as Whisper

from info_dump.ports import ListenResponse

_model: Whisper | None = None
_SAMPLE_RATE = 16000
_FRAME_DURATION_MS = 30
_FRAME_SIZE = int(_SAMPLE_RATE * _FRAME_DURATION_MS / 1000)


def _get_model() -> Whisper:
    """Get or create the singleton STT model."""
    global _model
    if _model is None:
        _model = Whisper.from_pretrained("mlx-community/whisper-large-v3-turbo")
    return _model


class MLXListener:
    """Whisper STT listener using mlx-audio with VAD."""

    def __init__(self, vad_aggressiveness: int = 2):
        """Initialize the listener.

        Args:
            vad_aggressiveness: VAD aggressiveness level (0-3), higher = more aggressive.
        """
        self._vad = webrtcvad.Vad(vad_aggressiveness)

    def listen(self, silence_timeout: float = 1.0) -> ListenResponse:
        """Listen for speech with VAD, return transcription when user stops.

        Args:
            silence_timeout: Seconds of silence to wait before stopping (default 1.0).

        Returns:
            ListenResponse with transcribed text and detected language.
        """
        frames: list[bytes] = []
        silent_frames = 0
        max_silent_frames = int(silence_timeout * 1000 / _FRAME_DURATION_MS)
        speech_started = False

        def callback(indata: np.ndarray, frame_count: int, time_info: dict, status: int) -> None:
            nonlocal silent_frames, speech_started

            audio_int16 = (indata[:, 0] * 32767).astype(np.int16)
            frame_bytes = audio_int16.tobytes()
            is_speech = self._vad.is_speech(frame_bytes, _SAMPLE_RATE)

            if is_speech:
                speech_started = True
                silent_frames = 0
                frames.append(frame_bytes)
            elif speech_started:
                silent_frames += 1
                frames.append(frame_bytes)

        with sd.InputStream(
            samplerate=_SAMPLE_RATE,
            channels=1,
            dtype=np.float32,
            blocksize=_FRAME_SIZE,
            callback=callback,
        ):
            while not speech_started or silent_frames < max_silent_frames:
                sd.sleep(int(_FRAME_DURATION_MS))

        if not frames:
            return ListenResponse(text="", language="en")

        audio_int16 = np.frombuffer(b"".join(frames), dtype=np.int16)
        audio_float = audio_int16.astype(np.float32) / 32767.0

        model = _get_model()
        result = model.generate(audio_float)

        return ListenResponse(
            text=result.text.strip(),
            language=getattr(result, "language", "en"),
        )
