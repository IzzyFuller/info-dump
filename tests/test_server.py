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

    @patch("info_dump.adapters.mlx_listener._get_model")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_returns_transcription(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_get_model: MagicMock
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
        mock_get_model.return_value = mock_model

        listener = MLXListener()
        result = listener.listen(silence_timeout=0.1)

        assert isinstance(result, ListenResponse)
        assert result.text == "Hello there"
        assert result.language == "en"

    @patch("info_dump.adapters.mlx_listener._get_model")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_no_speech_timeout(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_get_model: MagicMock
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

    @patch("info_dump.adapters.mlx_listener._get_model")
    @patch("info_dump.adapters.mlx_listener.sd")
    @patch("info_dump.adapters.mlx_listener.webrtcvad.Vad")
    def test_listen_custom_timeout(
        self, mock_vad_class: MagicMock, mock_sd: MagicMock, mock_get_model: MagicMock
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
        mock_get_model.return_value = mock_model

        listener = MLXListener()
        result = listener.listen(silence_timeout=2.0)

        assert result.text == "Test"
        assert sleep_count[0] >= 66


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
