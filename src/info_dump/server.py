from fastmcp import FastMCP

from info_dump.adapters.mlx_listener import MLXListener
from info_dump.adapters.mlx_speaker import MLXSpeaker
from info_dump.ports import GenerateAudioResponse, ListenResponse, SpeakRequest, SpeakResponse

mcp = FastMCP("info_dump")

_speaker: MLXSpeaker | None = None
_listener: MLXListener | None = None


def _get_speaker() -> MLXSpeaker:
    """Get or create the singleton speaker."""
    global _speaker
    if _speaker is None:
        _speaker = MLXSpeaker()
    return _speaker


def _get_listener() -> MLXListener:
    """Get or create the singleton listener."""
    global _listener
    if _listener is None:
        _listener = MLXListener()
    return _listener


@mcp.tool()
def speak(request: SpeakRequest) -> SpeakResponse:
    """Speak text aloud. Blocks until playback completes."""
    return _get_speaker().speak(request.text, request.voice)


@mcp.tool()
def listen(silence_timeout: float = 1.0) -> ListenResponse:
    """Listen for speech with VAD, return transcription when user stops talking."""
    return _get_listener().listen(silence_timeout=silence_timeout)


@mcp.tool()
def generate_audio(text: str, voice: str, output_path: str) -> GenerateAudioResponse:
    """Generate audio from text and save to file. For avatar rendering or non-playback uses."""
    return _get_speaker().generate_audio(text, voice, output_path)
