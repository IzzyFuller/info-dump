from typing import Protocol

from pydantic import BaseModel, Field


class SpeakRequest(BaseModel):
    """Request model for the speak tool."""

    text: str = Field(..., description="Text to speak aloud")
    voice: str = Field(..., description="Voice ID (e.g., 'af_nicole,am_puck' for blended)")


class SpeakResponse(BaseModel):
    """Response model for the speak tool."""

    success: bool
    duration_seconds: float = Field(..., description="Audio duration played")


class GenerateAudioResponse(BaseModel):
    """Response model for the generate_audio tool."""

    audio_path: str = Field(..., description="Path to the generated audio file")
    duration_seconds: float = Field(..., description="Audio duration in seconds")
    sample_rate: int = Field(..., description="Audio sample rate in Hz")


class ListenResponse(BaseModel):
    """Response model for the listen tool."""

    text: str = Field(..., description="Transcribed speech")
    language: str = Field(..., description="Detected language code")


class Speaker(Protocol):
    """Protocol for text-to-speech adapters."""

    def speak(self, text: str, voice: str) -> SpeakResponse:
        """Speak text, blocking until playback completes."""
        ...


class Listener(Protocol):
    """Protocol for speech-to-text adapters."""

    def listen(self, silence_timeout: float = 1.0) -> ListenResponse:
        """Listen for speech with VAD, return transcribed text when user stops."""
        ...
