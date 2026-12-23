import wave
from unittest.mock import Mock

import pytest
import requests

from longtail_tts.openrouter import OpenRouter, RefusedError


@pytest.fixture(autouse=True)
def post(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("longtail_tts.openrouter.time.sleep", Mock())
    response = Mock(
        status_code=200,
        headers={"Content-Type": "audio/pcm;rate=44100;channels=1"},
        content=b"\x01\x00\xfe\xff",
    )
    mock = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", mock)
    return mock


@pytest.mark.parametrize(
    "alias, model",
    [
        ("gemini-flash", "google/gemini-3.8-flash-tts"),
        ("gemini-lite", "google/gemini-3.8-flash-lite-tts"),
        ("fish-drama3", "fish-audio/drama-3"),
        ("eleven-v4-turbo", "elevenlabs/eleven-v4-turbo"),
    ],
)
def test_synthesis(post, tmp_path, alias, model):
    output = tmp_path / "audio" / "sentence.wav"
    OpenRouter(alias).synthesize("東京です。", output)
    assert post.call_count == 1
    assert post.call_args.args == ("https://openrouter.ai/api/v1/audio/speech",)
    args = post.call_args.kwargs
    assert args["headers"] == {"Authorization": "Bearer test-key"}
    assert args["allow_redirects"] is False
    provider = {"data_collection": "deny"}
    body = {"model": model, "input": "東京です。", "response_format": "pcm", "provider": provider}
    if alias.startswith("gemini"):
        body["voice"] = "Kore"
        provider["options"] = {
            "google-vertex": {"speech_config": {"language_code": "ja-JP"}},
            "google-ai-studio": {"speechConfig": {"languageCode": "ja-JP"}},
        }
    elif alias == "fish-drama3":
        body["instructions"] = "日本語で読み上げてください。"
    else:
        provider["zdr"] = True
        provider["options"] = {"elevenlabs": {"language_code": "ja"}}
        body["voice"] = "george"
    assert args["json"] == body
    with wave.open(str(output)) as wav:
        assert wav.getparams()[:4] == (1, 2, 44100, 2)
        assert wav.readframes(2) == post.return_value.content


def test_requires_key_and_text(monkeypatch, post, tmp_path):
    monkeypatch.chdir(tmp_path)
    for invalid in (" ", b"audio", {"text": "sample"}):
        with pytest.raises(ValueError, match="text"):
            OpenRouter("fish-drama3").synthesize(invalid, tmp_path / "audio.wav")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouter("fish-drama3")
    post.assert_not_called()


@pytest.mark.parametrize(
    "content, expected",
    [
        ("OPENROUTER_API_KEY=from-dotenv\n", "from-dotenv"),
        ('export OPENROUTER_API_KEY="quoted-key" # comment\n', "quoted-key"),
        ("# OPENROUTER_API_KEY=ignored\nOTHER=1\nOPENROUTER_API_KEY='single-key'\n", "single-key"),
        ("OPENROUTER_API_KEY=inline-key # trailing note\n", "inline-key"),
    ],
)
def test_loads_key_from_dotenv(monkeypatch, post, tmp_path, content, expected):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY")
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    OpenRouter("fish-drama3").synthesize("東京です。", tmp_path / "audio.wav")
    assert post.call_args.kwargs["headers"] == {"Authorization": f"Bearer {expected}"}


def test_env_var_overrides_dotenv_and_empty_dotenv_fails(monkeypatch, post, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=from-dotenv\n", encoding="utf-8")
    OpenRouter("fish-drama3").synthesize("東京です。", tmp_path / "audio.wav")
    assert post.call_args.kwargs["headers"] == {"Authorization": "Bearer test-key"}

    monkeypatch.delenv("OPENROUTER_API_KEY")
    (tmp_path / ".env").write_text("OPENROUTER_API_KEY=\n", encoding="utf-8")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouter("fish-drama3")


def test_only_moderation_is_a_refusal(post, tmp_path):
    client = OpenRouter("gemini-lite")
    response = post.return_value
    response.status_code = 400
    response.text = (
        '{"error":{"message":"Provider blocked this request through content moderation"}}'
    )
    with pytest.raises(RefusedError):
        client.synthesize("文", tmp_path / "test.wav")
    response.text = '{"error":{"message":"PROHIBITED_CONTENT"}}'
    with pytest.raises(RefusedError):
        client.synthesize("文", tmp_path / "test.wav")
    response.text = '{"error":{"message":"Invalid language"}}'
    with pytest.raises(RuntimeError, match="HTTP 400"):
        client.synthesize("文", tmp_path / "test.wav")
    assert post.call_count == 3
    assert not list(tmp_path.iterdir())


def test_bounded_retries(post, tmp_path):
    client = OpenRouter("gemini-flash")
    throttled = Mock(spec_set=["status_code"], status_code=429)
    post.side_effect = [requests.Timeout(), throttled, post.return_value]
    client.synthesize("文", tmp_path / "test.wav")
    assert post.call_count == 3
    post.reset_mock()
    post.side_effect = None
    post.return_value.status_code = 503
    with pytest.raises(RuntimeError, match="HTTP 503"):
        client.synthesize("文", tmp_path / "error.wav")
    assert post.call_count == 7


@pytest.mark.parametrize(
    "content_type, pcm",
    [
        ("audio/pcm", b"12"),
        ("audio/mpeg;rate=24000", b"12"),
        ("audio/pcm;rate=24000;channels=2", b"1234"),
        ("audio/pcm;rate=24000", b""),
        ("audio/pcm;rate=24000", b"1"),
    ],
)
def test_invalid_pcm_preserves_existing_file(post, tmp_path, content_type, pcm):
    post.return_value.headers["Content-Type"] = content_type
    post.return_value.content = pcm
    output = tmp_path / "test.wav"
    output.write_bytes(b"original")
    with pytest.raises(ValueError, match="PCM"):
        OpenRouter("fish-drama3").synthesize("文", output)
    assert output.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [output]
