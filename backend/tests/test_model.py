import base64
from threading import Event

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app.main import Generation, app
from app.model import DecodeState, distribution, get_observatory


def array(encoded):
    return np.frombuffer(base64.b64decode(encoded), dtype="<f4")


@pytest.fixture(scope="module")
def model():
    return get_observatory()


def step(model, prompt="The capital of France is", seed=42):
    settings = Generation(prompt=prompt, limit=2, seed=seed)
    ids = model.tokenize(settings.prompt, settings.limit)
    return ids, model.step(ids, DecodeState(), settings, torch.Generator().manual_seed(seed), Event())


def test_architecture_and_instrumentation(model):
    info = model.metadata()
    assert (info["parameters"], info["blocks"], info["heads"], info["width"]) == (124439808, 12, 12, 768)
    assert (info["intermediate"], info["vocabulary"], info["context"]) == (3072, 50257, 1024)
    assert info["device"] in ("mps", "cuda", "cpu")
    ids, frame = step(model)
    assert len(frame["layers"]) == 12
    assert array(frame["embedding"]["values"]).shape == (768,)
    for block in frame["layers"]:
        attention = array(block["attention"]).reshape(12, len(ids), len(ids))
        np.testing.assert_allclose(attention.sum(axis=-1), 1, atol=1e-5)
        assert np.max(np.triu(attention, 1)) == 0
        assert np.min(attention) >= 0
        assert array(block["mlp.act"]["values"]).shape == (3072,)
        np.testing.assert_allclose(
            array(block["input"]["values"]) + array(block["attn"]["values"]) + array(block["mlp"]["values"]),
            array(block["residual"]["values"]), atol=3e-5,
        )
    with torch.inference_mode():
        reference = model.model(torch.tensor([ids], device=info["device"])).logits[0, -1].float().cpu().softmax(-1)
    for candidate in frame["candidates"]:
        assert candidate["raw"] == pytest.approx(float(reference[candidate["id"]]), abs=2e-5)


def test_cache_determinism_and_different_prompt(model):
    settings = Generation(prompt="Artificial intelligence will", limit=2)
    ids = model.tokenize(settings.prompt, settings.limit)
    state = DecodeState()
    rng = torch.Generator().manual_seed(settings.seed)
    first = model.step(ids, state, settings, rng, Event())
    _, duplicate = step(model, settings.prompt)
    assert first["selected"] == duplicate["selected"]
    assert first["candidates"] == duplicate["candidates"]
    ids.append(first["selected"]["id"])
    cached = model.step(ids, state, settings, rng, Event())
    fresh = model.step(ids, DecodeState(), settings, torch.Generator().manual_seed(settings.seed), Event())
    for new, reference in zip(cached["layers"], fresh["layers"]):
        np.testing.assert_allclose(array(new["attention"]), array(reference["attention"]), atol=2e-4)
        np.testing.assert_allclose(array(new["mlp.act"]["values"]), array(reference["mlp.act"]["values"]), atol=1e-3)
    _, other = step(model, "The human brain contains")
    assert first["embedding"]["values"] != other["embedding"]["values"]
    assert first["candidates"] != other["candidates"]


def test_distribution_and_input_validation(model):
    logits = torch.tensor([6.5, 2.0, 1.0, -3.0])
    raw, filtered = distribution(logits, 1, 2, .7, False)
    assert raw.sum().item() == pytest.approx(1)
    assert filtered.tolist() == [1, 0, 0, 0]
    _, filtered = distribution(logits, .75, 2, 1, False)
    assert filtered.sum().item() == pytest.approx(1)
    assert torch.count_nonzero(filtered) == 2
    with pytest.raises(ValueError):
        model.tokenize("   ", 4)
    with pytest.raises(ValueError, match="fit"):
        model.tokenize(" apple" * 1020, 8)


def wait_event(socket, event):
    while True:
        message = socket.receive_json()
        if message["event"] == event:
            return message
        assert message["event"] != "error", message


def test_websocket_streaming_and_cancellation(model, monkeypatch):
    monkeypatch.setenv("SYNAPSE_MODEL", "gpt2")
    settings = Generation(prompt="Once upon a time", limit=2, greedy=True).model_dump()
    with TestClient(app) as client:
        with client.websocket_connect("/ws") as socket:
            ready = wait_event(socket, "model_ready")
            socket.send_json({"action": "generate", "generation": "test", "settings": settings})
            started = wait_event(socket, "generation_started")
            first = wait_event(socket, "token_step")
            second = wait_event(socket, "token_step")
            done = wait_event(socket, "generation_completed")
            assert ready["session"] == first["session"] == done["session"]
            assert ready["sequence"] < started["sequence"] < first["sequence"] < second["sequence"] < done["sequence"]
            assert first["step"] == 0 and second["step"] == 1 and done["data"]["count"] == 2
            assert second["data"]["text"].startswith(settings["prompt"])
            socket.send_json({"action": "generate", "generation": "cancel", "settings": {**settings, "limit": 64}})
            wait_event(socket, "token_step")
            socket.send_json({"action": "cancel", "generation": "cancel"})
            cancelled = wait_event(socket, "generation_cancelled")
            assert 1 <= cancelled["data"]["count"] < 64


def test_qwen_gqa_chat_and_instrumented_logits():
    from huggingface_hub import try_to_load_from_cache

    from app.adapters import QWEN

    if not isinstance(try_to_load_from_cache(QWEN.model, "model.safetensors", revision=QWEN.revision), str):
        pytest.skip("Pinned Qwen checkpoint is absent from the local cache")
    model = get_observatory("qwen")
    info = model.metadata()
    assert (info["blocks"], info["heads"], info["kvHeads"], info["width"], info["intermediate"]) == (28, 12, 2, 1536, 8960)
    assert (info["normalization"], info["activation"], info["positionEncoding"]) == ("RMSNorm", "SwiGLU", "Rotary (RoPE)")
    prompt = "What is the capital of France?"
    settings = Generation(prompt=prompt, limit=8, greedy=True, repetition_penalty=1.1, concise=True)
    history = [{"role": "user", "content": "Hello, my name is Lalith."}, {"role": "assistant", "content": "Hello, Lalith!"}]
    ids = model.tokenize(prompt, settings.limit, history, concise=True)
    assert "Hello, my name is Lalith." in model.tokenizer.decode(ids)
    assert [token["id"] for token in model.prompt_tokens(prompt, ids)] == model.tokenizer.encode(prompt)
    frame = model.step(ids, DecodeState(), settings, torch.Generator().manual_seed(42), Event())
    assert len(frame["layers"]) == 28 and prompt not in frame["text"] and "<|im_start|>" not in frame["text"]
    assert frame["position"]["cos"]["size"] == info["headWidth"]
    assert frame["layers"][0]["q"]["size"] == 1536
    assert frame["layers"][0]["k"]["size"] == frame["layers"][0]["v"]["size"] == 256
    assert frame["layers"][0]["mlp.act"]["size"] == 8960
    assert frame["layers"][0]["gateActivation"]["size"] == 8960
    with torch.inference_mode():
        reference = model.model(torch.tensor([ids], device=info["device"]), logits_to_keep=1).logits[0, -1].float().cpu()
    for candidate in frame["candidates"]:
        assert candidate["logit"] == pytest.approx(float(reference[candidate["id"]]), abs=1e-5)
    first = frame["layers"][0]
    attention = array(first["attention"]).reshape(12, 16, 16)
    np.testing.assert_allclose(np.triu(attention, 1), 0, atol=1e-8)
    assert (attention >= 0).all() and (attention.sum(axis=2) <= 1.004).all()
    assert array(first["scores"]).reshape(12, 16).shape == (12, 16)
