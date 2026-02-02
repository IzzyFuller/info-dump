from collections.abc import Callable

from info_dump.ports import Listener, Speaker


def converse(
    speaker: Speaker,
    listener: Listener,
    on_input: Callable[[str], str],
    stop_phrase: str | None = "goodbye",
    voice: str = "af_heart",
) -> None:
    """Run a continuous conversation loop.

    1. Listen for user speech (VAD detects end of utterance)
    2. Call on_input callback with transcribed text
    3. Speak the response (blocks until done)
    4. Repeat until stop_phrase detected

    Args:
        speaker: A Speaker implementation for TTS.
        listener: A Listener implementation for STT.
        on_input: Callback that takes user text and returns response text.
        stop_phrase: Optional phrase to end conversation (case-insensitive).
                    Set to None to run indefinitely.
        voice: Voice ID for TTS (default "af_heart").
    """
    while True:
        user_response = listener.listen()
        user_text = user_response.text

        if stop_phrase and stop_phrase.lower() in user_text.lower():
            speaker.speak("Goodbye!", voice=voice)
            break

        response = on_input(user_text)
        speaker.speak(response, voice=voice)
