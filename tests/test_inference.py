"""CPU-only tests. LONGTAIL_TEST_MODEL optionally points to a downloaded snapshot."""

import hashlib
import json
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import soundfile as sf
import torch

from longtail_tts import inference, resources


@pytest.mark.parametrize("alias", ["longtail-tts", "qwen-1.7b", "qwen-0.6b"])
def test_download_uses_configured_repo_id(alias, monkeypatch, tmp_path):
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(resources, "snapshot_download", download)
    spec = resources.RESOURCES["model" if alias == "longtail-tts" else alias]
    assert resources.download_model(alias) == tmp_path
    download.assert_called_once_with(spec["repo_id"])


def test_registered_speaker_and_reference_audio_are_exclusive(tmp_path):
    ref = tmp_path / "ref.wav"
    sf.write(ref, [0.0, 0.5], 24000)
    assert inference.voice_options("longtail-tts", None, None) == {
        "task_type": "CustomVoice",
        "language": "Auto",
        "speaker": "ref_audio",
        "instruct": "",
    }
    assert inference.voice_options("qwen-1.7b", None, ref) == {
        "task_type": "Base",
        "language": "Japanese",
        "ref_audio": str(ref.resolve()),
        "x_vector_only_mode": True,
    }
    assert inference.voice_options("qwen-0.6b", "Auto", ref)["language"] == "Auto"
    with pytest.raises(ValueError, match="--ref-audio"):
        inference.voice_options("longtail-tts", None, ref)
    with pytest.raises(ValueError, match="--ref-audio"):
        inference.voice_options("qwen-1.7b", ref_audio=tmp_path / "missing.wav")


def test_voice_manifest_hashes_reference_without_changing_voice(tmp_path):
    ref = tmp_path / "ref.wav"
    sf.write(ref, [0.0, 0.5], 24000)
    voice = inference.voice_options("qwen-1.7b", ref_audio=ref)
    original = voice.copy()
    manifest = inference.voice_manifest("qwen-1.7b", voice)
    assert voice == original
    assert "ref_audio" not in manifest
    assert manifest["ref_sha256"] == hashlib.sha256(ref.read_bytes()).hexdigest()


@pytest.mark.parametrize("model, size", [("qwen-1.7b", 2048), ("qwen-0.6b", 1024)])
def test_default_qwen_voice_uses_bundled_xvector(model, size, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    monkeypatch.chdir(tmp_path)
    voice = inference.voice_options(model)
    assert voice["task_type"] == "Base" and voice["language"] == "Japanese"
    assert voice["x_vector_only_mode"] is True and "ref_audio" not in voice
    talker = {"codec_language_id": {"japanese": 10}, "spk_is_dialect": {}}
    prompt = inference.make_prompt("日本語", voice, talker, Mock(), Mock(return_value=10))
    info = prompt["additional_information"]
    (clone,) = info["voice_clone_prompt"]
    vector = load_file(inference.QWEN_XVECTORS[model])["ref_audio"]
    assert vector.shape == (size,) and vector.dtype == torch.bfloat16
    assert clone == {"ref_spk_embedding": vector.tolist()}
    json.dumps(info, allow_nan=False)


@pytest.mark.parametrize("model", ["longtail-tts", "qwen-1.7b"])
def test_prompt_uses_talker_length_and_preserves_digits(model, tmp_path):
    ref = tmp_path / "ref.wav"
    ref.touch()
    voice = inference.voice_options(model, None, ref if model == "qwen-1.7b" else None)
    talker = {"codec_language_id": {"japanese": 10}, "spk_is_dialect": {}}
    tokenize, estimate = Mock(), Mock(return_value=17)
    prompt = inference.make_prompt("第１０回", voice, talker, tokenize, estimate)
    fields = dict(voice, text="第１０回", non_streaming_mode=True, max_new_tokens=2048)
    info = {key: [value] for key, value in fields.items()}
    estimate.assert_called_once_with(
        additional_information=info,
        task_type=voice["task_type"],
        tokenize_prompt=tokenize,
        **talker,
    )
    assert prompt == {"prompt_token_ids": [0] * 17, "additional_information": info}


@pytest.mark.parametrize(
    "chunks, rate",
    [
        ([torch.tensor([[0.5, 0.0]]), torch.tensor([[-0.5]])], [24000, 24000]),
        ([torch.tensor([0.5, 0.0]), torch.empty(0), torch.tensor([-0.5])], torch.tensor(24000)),
        (torch.tensor([[[0.5, 0.0, -0.5]]]), 24000),
    ],
)
def test_save_audio_joins_chunks(tmp_path, chunks, rate):
    path = tmp_path / "audio.wav"
    inference.save_audio({"audio": chunks, "sr": rate}, path)
    samples, rate = sf.read(path)
    assert rate == 24000 and sf.info(path).subtype == "PCM_16"
    assert samples.tolist() == [0.5, 0.0, -0.5]


def test_batched_generation_handles_out_of_order_results(tmp_path, monkeypatch):
    talker = {"codec_language_id": {}, "spk_is_dialect": {}, "spk_id": {"ref_audio": 3000}}
    config = {"tts_model_type": "custom_voice", "talker_config": talker}
    (tmp_path / "config.json").write_text(json.dumps(config))
    engine, params = Mock(), Mock()
    engine.resolve_sampling_params_list.return_value = [params]
    omni = Mock()
    omni.Omni.return_value = engine
    module = Mock()
    talker_class = module.Qwen3TTSTalkerForConditionalGeneration
    talker_class.estimate_prompt_len_from_additional_information.return_value = 12
    monkeypatch.setitem(sys.modules, "transformers", Mock())
    monkeypatch.setitem(sys.modules, "vllm_omni", omni)
    monkeypatch.setitem(
        sys.modules, "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker", module
    )
    outputs = []
    for index in [1, 0]:
        result = Mock(request_id=f"{index}_uuid")
        result.request_output.outputs = [Mock(multimodal_output=index)]
        outputs.append(result)
    engine.generate.return_value = outputs
    saved = {}
    monkeypatch.setattr(inference, "save_audio", lambda value, path: saved.update({path: value}))
    voice = inference.voice_options("longtail-tts", None, None)
    tasks = [("一", tmp_path / "first.wav"), ("二", tmp_path / "second.wav")]
    inference.synthesize(tmp_path, voice, tasks, batch_size=2)
    assert saved == {tasks[0][1]: 0, tasks[1][1]: 1}
    assert engine.generate.call_args.kwargs["sampling_params_list"] == [params]
    assert params.max_tokens == 2048 and params.seed == 42
    engine.close.assert_called_once()


@pytest.mark.parametrize(
    "samples, rate",
    [
        ([], 24000),
        (torch.empty(0), 24000),
        (torch.tensor([float("nan")]), 24000),
        (torch.zeros(2, 4), 24000),
        ([torch.zeros(1, 4), torch.zeros(2, 4)], 24000),
        (torch.zeros(4), 16000),
        (torch.zeros(4), []),
        ([torch.zeros(4), torch.zeros(4)], [16000, 24000]),
        (torch.zeros(4), torch.tensor([24000, 24000])),
    ],
)
def test_invalid_audio_is_never_saved(samples, rate, tmp_path):
    with pytest.raises(ValueError, match="Invalid audio"):
        inference.save_audio({"audio": samples, "sr": rate}, tmp_path / "test.wav")
    assert not list(tmp_path.iterdir())


def test_validate_checkpoint_rejects_mismatched_configs():
    talker = {"spk_id": {"ref_audio": 3000}, "hidden_size": 2048}
    custom_config = {"tts_model_type": "custom_voice", "talker_config": talker}
    base_config = {"tts_model_type": "base", "talker_config": talker}

    with pytest.raises(ValueError, match="does not match"):
        inference._validate_checkpoint(
            base_config, {"task_type": "CustomVoice", "speaker": "ref_audio"}
        )
    with pytest.raises(ValueError, match="Unregistered speaker"):
        inference._validate_checkpoint(
            custom_config, {"task_type": "CustomVoice", "speaker": "other"}
        )
    with pytest.raises(ValueError, match="2048-element x-vector"):
        inference._validate_checkpoint(
            base_config,
            {"task_type": "Base", "voice_clone_prompt": {"ref_spk_embedding": [0.0] * 10}},
        )


def test_speaker_xvector():
    from safetensors.torch import load_file

    path = Path(__file__).resolve().parents[1] / "assets" / "ref_audio_xvector.safetensors"
    speaker = inference.RESOURCES["model"]["speaker"]
    tensors = load_file(path)
    assert set(tensors) == {speaker}
    vector = tensors[speaker]
    assert vector.shape == (2048,) and vector.dtype == torch.bfloat16
    assert torch.isfinite(vector).all()

    if model := os.getenv("LONGTAIL_TEST_MODEL"):
        from safetensors import safe_open

        directory = Path(model)
        config = json.loads((directory / "config.json").read_text())
        row = config["talker_config"]["spk_id"][speaker]
        with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
            expected = weights.get_slice("talker.model.codec_embedding.weight")[row]
            assert torch.equal(vector.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not os.getenv("LONGTAIL_TEST_MODEL"), reason="No local model supplied")
def test_fullwidth_digit_embeddings():
    from safetensors import safe_open
    from transformers import AutoTokenizer

    directory = Path(os.environ["LONGTAIL_TEST_MODEL"])
    assert directory.is_dir()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as weights:
        rows = weights.get_slice("talker.model.text_embedding.weight")
        for full, ascii_digit in zip("０１２３４５６７８９", "0123456789", strict=True):
            (a,) = tokenizer.encode(full, add_special_tokens=False)
            (b,) = tokenizer.encode(ascii_digit, add_special_tokens=False)
            assert a != b and torch.equal(rows[a], rows[b])
