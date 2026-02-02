from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset singleton models between tests."""
    import info_dump.adapters.mlx_listener as listener_module
    import info_dump.adapters.mlx_speaker as speaker_module

    speaker_module._model = None
    listener_module._model = None
    yield
    speaker_module._model = None
    listener_module._model = None


class TestMLXSpeaker:
    """Tests for the MLXSpeaker adapter."""

    @patch("info_dump.adapters.mlx_speaker.load_model")
    @patch("info_dump.adapters.mlx_speaker.AudioPlayer")
    def test_speak_success(self, mock_player_class: MagicMock, mock_load_model: MagicMock) -> None:
        """speak() returns success with duration when TTS generates audio."""
        import mlx.core as mx

        from info_dump.adapters.mlx_speaker import MLXSpeaker
        from info_dump.ports import SpeakResponse

        mock_result = MagicMock()
        mock_result.audio = mx.zeros(24000)
        mock_model = MagicMock()
        mock_model.generate.return_value = [mock_result]
        mock_model.sample_rate = 24000
        mock_load_model.return_value = mock_model

        mock_player = MagicMock()
        mock_player_class.return_value = mock_player

        speaker = MLXSpeaker()
        result = speaker.speak("Hello world", "af_heart")

        assert isinstance(result, SpeakResponse)
        assert result.success is True
        assert result.duration_seconds == pytest.approx(1.0, rel=0.01)
        mock_player.queue_audio.assert_called_once()
        mock_player.wait_for_drain.assert_called_once()
        mock_player.stop.assert_called_once()

    @patch("info_dump.adapters.mlx_speaker.load_model")
    @patch("info_dump.adapters.mlx_speaker.AudioPlayer")
    def test_speak_empty_audio(
        self, mock_player_class: MagicMock, mock_load_model: MagicMock
    ) -> None:
        """speak() returns failure when TTS generates no audio."""
        from info_dump.adapters.mlx_speaker import MLXSpeaker
        from info_dump.ports import SpeakResponse

        mock_model = MagicMock()
        mock_model.generate.return_value = []
        mock_model.sample_rate = 24000
        mock_load_model.return_value = mock_model

        mock_player = MagicMock()
        mock_player_class.return_value = mock_player

        speaker = MLXSpeaker()
        result = speaker.speak("", "af_heart")

        assert isinstance(result, SpeakResponse)
        assert result.success is False
        assert result.duration_seconds == 0.0

    @patch("info_dump.adapters.mlx_speaker.load_model")
    @patch("info_dump.adapters.mlx_speaker.AudioPlayer")
    def test_speak_voice_blending(
        self, mock_player_class: MagicMock, mock_load_model: MagicMock
    ) -> None:
        """speak() passes blended voice ID to model."""
        import mlx.core as mx

        from info_dump.adapters.mlx_speaker import MLXSpeaker

        mock_result = MagicMock()
        mock_result.audio = mx.zeros(12000)
        mock_model = MagicMock()
        mock_model.generate.return_value = [mock_result]
        mock_model.sample_rate = 24000
        mock_load_model.return_value = mock_model

        mock_player = MagicMock()
        mock_player_class.return_value = mock_player

        speaker = MLXSpeaker()
        speaker.speak("Test", "af_nicole,am_puck")

        mock_model.generate.assert_called_once_with(text="Test", voice="af_nicole,am_puck")


class TestMLXListener:
    """Tests for the MLXListener adapter."""

    @patch("info_dump.adapters.mlx_listener.Whisper")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_returns_transcription(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_whisper: MagicMock
    ) -> None:
        """listen() returns transcribed text from STT model."""
        import numpy as np

        from info_dump.adapters.mlx_listener import MLXListener
        from info_dump.ports import ListenResponse

        mock_vad = MagicMock()
        speech_calls = [True, True, True, False, False, False]
        speech_iter = iter(speech_calls)
        mock_vad.is_speech.side_effect = lambda *args: next(speech_iter, False)
        mock_vad_class.return_value = mock_vad

        audio_data = np.zeros((480, 1), dtype=np.float32)

        class FakeInputStream:
            def __init__(self, **kwargs):
                self.callback = kwargs.get("callback")

            def __enter__(self):
                for _ in range(6):
                    self.callback(audio_data, 480, {}, 0)
                return self

            def __exit__(self, *args):
                pass

        mock_sd.InputStream = FakeInputStream
        mock_sd.sleep = MagicMock()

        mock_stt_result = MagicMock()
        mock_stt_result.text = "  Hello there  "
        mock_stt_result.language = "en"
        mock_model = MagicMock()
        mock_model.generate.return_value = mock_stt_result
        mock_whisper.from_pretrained.return_value = mock_model

        listener = MLXListener()
        result = listener.listen(silence_timeout=0.1)

        assert isinstance(result, ListenResponse)
        assert result.text == "Hello there"
        assert result.language == "en"

    @patch("info_dump.adapters.mlx_listener.Whisper")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_no_speech_timeout(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_whisper: MagicMock
    ) -> None:
        """listen() eventually times out when no speech detected."""

        from info_dump.adapters.mlx_listener import MLXListener

        mock_vad = MagicMock()
        mock_vad.is_speech.return_value = False
        mock_vad_class.return_value = mock_vad

        call_count = [0]

        class FakeInputStream:
            def __init__(self, **kwargs):
                self.callback = kwargs.get("callback")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

        mock_sd.InputStream = FakeInputStream

        def fake_sleep(ms):
            call_count[0] += 1
            if call_count[0] > 50:
                raise KeyboardInterrupt("Test timeout")

        mock_sd.sleep = fake_sleep

        listener = MLXListener()
        with pytest.raises(KeyboardInterrupt):
            listener.listen(silence_timeout=0.1)

    @patch("info_dump.adapters.mlx_listener.Whisper")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_custom_timeout(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_whisper: MagicMock
    ) -> None:
        """listen() respects custom silence timeout."""
        import numpy as np

        from info_dump.adapters.mlx_listener import MLXListener

        mock_vad = MagicMock()
        speech_sequence = [True] * 5 + [False] * 100
        speech_iter = iter(speech_sequence)
        mock_vad.is_speech.side_effect = lambda *args: next(speech_iter, False)
        mock_vad_class.return_value = mock_vad

        audio_data = np.zeros((480, 1), dtype=np.float32)
        callback_holder = [None]

        class FakeInputStream:
            def __init__(self, **kwargs):
                callback_holder[0] = kwargs.get("callback")

            def __enter__(self):
                for _ in range(5):
                    callback_holder[0](audio_data, 480, {}, 0)
                return self

            def __exit__(self, *args):
                pass

        mock_sd.InputStream = FakeInputStream

        sleep_count = [0]

        def counting_sleep(ms):
            sleep_count[0] += 1
            if callback_holder[0] and sleep_count[0] <= 70:
                callback_holder[0](audio_data, 480, {}, 0)

        mock_sd.sleep = counting_sleep

        mock_stt_result = MagicMock()
        mock_stt_result.text = "Test"
        mock_stt_result.language = "en"
        mock_model = MagicMock()
        mock_model.generate.return_value = mock_stt_result
        mock_whisper.from_pretrained.return_value = mock_model

        listener = MLXListener()
        result = listener.listen(silence_timeout=2.0)

        assert result.text == "Test"
        assert sleep_count[0] >= 66


class TestConverse:
    """E2E test for the conversation loop."""

    @patch("info_dump.adapters.mlx_speaker.load_model")
    @patch("info_dump.adapters.mlx_speaker.AudioPlayer")
    @patch("info_dump.adapters.mlx_listener.Whisper")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_multi_turn_conversation_with_custom_voice(
        self,
        mock_vad_class: MagicMock,
        mock_sd: MagicMock,
        mock_whisper: MagicMock,
        mock_player_class: MagicMock,
        mock_tts_model: MagicMock,
    ) -> None:
        """Full conversation: multiple turns, case-insensitive stop phrase, custom voice."""
        import mlx.core as mx
        import numpy as np

        from info_dump.adapters.mlx_listener import MLXListener
        from info_dump.adapters.mlx_speaker import MLXSpeaker
        from info_dump.dialogue import converse

        # Set up TTS mock
        mock_result = MagicMock()
        mock_result.audio = mx.zeros(12000)
        mock_model = MagicMock()
        mock_model.generate.return_value = [mock_result]
        mock_model.sample_rate = 24000
        mock_tts_model.return_value = mock_model

        mock_player = MagicMock()
        mock_player_class.return_value = mock_player

        # Set up STT mock - returns 3 utterances, last one triggers stop
        utterances = ["hello", "how are you", "GoodBye"]  # Mixed case stop phrase
        utterance_iter = iter(utterances)

        mock_stt_result = MagicMock()
        mock_stt_result.language = "en"

        def next_utterance():
            mock_stt_result.text = next(utterance_iter)
            return mock_stt_result

        mock_stt = MagicMock()
        mock_stt.generate.side_effect = lambda _: next_utterance()
        mock_whisper.from_pretrained.return_value = mock_stt

        # Set up VAD - each listen() call needs: speech detected, then silence
        # Default silence_timeout=1.0s with 30ms frames = 33 silent frames needed
        # 3 calls to listen(), each needs: 2 speech + 35 silence
        mock_vad = MagicMock()
        speech_pattern = ([True, True] + [False] * 35) * 3
        speech_iter = iter(speech_pattern)
        mock_vad.is_speech.side_effect = lambda *args: next(speech_iter, False)
        mock_vad_class.return_value = mock_vad

        audio_data = np.zeros((480, 1), dtype=np.float32)
        callback_holder = [None]

        class FakeInputStream:
            def __init__(self, **kwargs):
                callback_holder[0] = kwargs.get("callback")

            def __enter__(self):
                # Fire initial callbacks to start speech detection
                for _ in range(2):
                    callback_holder[0](audio_data, 480, {}, 0)
                return self

            def __exit__(self, *args):
                pass

        mock_sd.InputStream = FakeInputStream

        # Sleep must continue firing callbacks so silence_frames accumulates
        def fake_sleep(ms):
            if callback_holder[0]:
                callback_holder[0](audio_data, 480, {}, 0)

        mock_sd.sleep = fake_sleep

        # Track responses
        received = []

        def on_input(text: str) -> str:
            received.append(text)
            return f"You said: {text}"

        speaker = MLXSpeaker()
        listener = MLXListener()

        converse(speaker, listener, on_input, stop_phrase="goodbye", voice="am_echo")

        # Verify conversation flow
        assert received == ["hello", "how are you"]  # Stop phrase not passed to callback

        # Verify TTS was called with correct voice for responses + goodbye
        speak_calls = [call[1]["voice"] for call in mock_model.generate.call_args_list]
        assert all(v == "am_echo" for v in speak_calls)


class TestGenerateAudioTool:
    """Tests for the generate_audio MCP tool."""

    @pytest.fixture
    async def client(self):
        """Create test client connected to in-memory server."""
        from fastmcp import Client

        from info_dump.server import mcp

        async with Client(mcp) as client:
            yield client

    @patch("info_dump.adapters.mlx_speaker.sf")
    @patch("info_dump.adapters.mlx_speaker.load_model")
    async def test_generate_audio_returns_file_path(
        self, mock_load_model: MagicMock, mock_sf: MagicMock, client, tmp_path
    ) -> None:
        """generate_audio tool saves WAV and returns path with metadata."""
        import mlx.core as mx

        mock_result = MagicMock()
        mock_result.audio = mx.zeros(24000)
        mock_model = MagicMock()
        mock_model.generate.return_value = [mock_result]
        mock_model.sample_rate = 24000
        mock_load_model.return_value = mock_model

        output_path = str(tmp_path / "output.wav")
        result = await client.call_tool(
            "generate_audio",
            {"text": "Hello", "voice": "af_heart", "output_path": output_path},
        )

        assert output_path in str(result.data)
        mock_sf.write.assert_called_once()


class TestSpeakTool:
    """E2E tests for the speak MCP tool."""

    @pytest.fixture
    async def client(self):
        """Create test client connected to in-memory server."""
        from fastmcp import Client

        from info_dump.server import mcp

        async with Client(mcp) as client:
            yield client

    @pytest.fixture(autouse=True)
    def reset_all_singletons(self):
        """Reset all singletons between tests."""
        import info_dump.adapters.mlx_speaker as speaker_module
        import info_dump.server as server_module

        server_module._speaker = None
        server_module._listener = None
        speaker_module._model = None
        speaker_module._player = None
        yield
        server_module._speaker = None
        server_module._listener = None
        speaker_module._model = None
        speaker_module._player = None

    @patch("info_dump.adapters.mlx_speaker.AudioPlayer")
    @patch("info_dump.adapters.mlx_speaker.load_model")
    async def test_speak_via_mcp(
        self, mock_load_model: MagicMock, mock_player_class: MagicMock, client
    ) -> None:
        """speak tool plays audio and returns success."""
        import mlx.core as mx

        mock_result = MagicMock()
        mock_result.audio = mx.zeros(24000)
        mock_model = MagicMock()
        mock_model.generate.return_value = [mock_result]
        mock_model.sample_rate = 24000
        mock_load_model.return_value = mock_model

        mock_player = MagicMock()
        mock_player_class.return_value = mock_player

        result = await client.call_tool(
            "speak",
            {"request": {"text": "Hello world", "voice": "af_heart"}},
        )

        assert "success" in str(result.data).lower() or "true" in str(result.data).lower()
        mock_player.queue_audio.assert_called_once()
        mock_player.wait_for_drain.assert_called_once()


class TestListenTool:
    """E2E tests for the listen MCP tool."""

    @pytest.fixture
    async def client(self):
        """Create test client connected to in-memory server."""
        from fastmcp import Client

        from info_dump.server import mcp

        async with Client(mcp) as client:
            yield client

    @pytest.fixture(autouse=True)
    def reset_all_singletons(self):
        """Reset all singletons between tests."""
        import info_dump.adapters.mlx_listener as listener_module
        import info_dump.server as server_module

        server_module._speaker = None
        server_module._listener = None
        listener_module._model = None
        yield
        server_module._speaker = None
        server_module._listener = None
        listener_module._model = None

    @patch("info_dump.adapters.mlx_listener.Whisper")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    async def test_listen_via_mcp(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_whisper: MagicMock, client
    ) -> None:
        """listen tool captures speech and returns transcription."""
        import numpy as np

        mock_vad = MagicMock()
        speech_pattern = [True, True] + [False] * 35
        speech_iter = iter(speech_pattern)
        mock_vad.is_speech.side_effect = lambda *args: next(speech_iter, False)
        mock_vad_class.return_value = mock_vad

        audio_data = np.zeros((480, 1), dtype=np.float32)
        callback_holder = [None]

        class FakeInputStream:
            def __init__(self, **kwargs):
                callback_holder[0] = kwargs.get("callback")

            def __enter__(self):
                for _ in range(2):
                    callback_holder[0](audio_data, 480, {}, 0)
                return self

            def __exit__(self, *args):
                pass

        mock_sd.InputStream = FakeInputStream

        def fake_sleep(ms):
            if callback_holder[0]:
                callback_holder[0](audio_data, 480, {}, 0)

        mock_sd.sleep = fake_sleep

        mock_stt_result = MagicMock()
        mock_stt_result.text = "Hello from MCP"
        mock_stt_result.language = "en"
        mock_model = MagicMock()
        mock_model.generate.return_value = mock_stt_result
        mock_whisper.from_pretrained.return_value = mock_model

        result = await client.call_tool("listen", {"silence_timeout": 1.0})

        assert "Hello from MCP" in str(result.data)
