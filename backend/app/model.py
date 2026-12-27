"""Bounded tracing and decoding shared by the model adapters."""
from __future__ import annotations

import base64
import gc
import os
from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Lock
from time import perf_counter

import numpy as np
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from .adapters import ADAPTERS, CHECKPOINTS, GPT2
from .hardware import clear_cache, device, memory_usage

MODEL = GPT2.model
REVISION = GPT2.revision
WINDOW = 16
PROFILE_SAMPLES = 96
MAX_TRACE_CONTEXT = 2048


def pack(values):
    return base64.b64encode(np.asarray(values, dtype="<f4").tobytes()).decode("ascii")


def profile(values, compact=False):
    size = len(values)
    indices = np.argpartition(-np.abs(values), min(7, size - 1))[:8]
    indices = indices[np.argsort(-np.abs(values[indices]), kind="stable")]
    stride = (size + PROFILE_SAMPLES - 1) // PROFILE_SAMPLES if compact else 1
    return {
        "values": pack(values[::stride]), "stride": stride, "size": size,
        "mean": float(values.mean()), "std": float(values.std()),
        "min": float(values.min()), "max": float(values.max()),
        "rms": float(np.sqrt(np.mean(np.square(values)))),
        "top": [[int(i), float(values[i])] for i in indices],
    }


def distribution(logits, temperature, top_k, top_p, greedy, repetition=1, seen=(), banned=()):
    raw = logits.softmax(-1)
    adjusted = logits.clone()
    if repetition != 1 and seen:
        ids = list(set(seen))
        scores = adjusted[ids]
        adjusted[ids] = torch.where(scores < 0, scores * repetition, scores / repetition)
    if banned:
        adjusted[list(banned)] = -torch.inf
    if greedy:
        sampled = torch.zeros_like(raw)
        sampled[adjusted.argmax()] = 1
        return raw, sampled
    if top_k and top_k < len(adjusted):
        ranked, ids = (adjusted / temperature).topk(top_k)
    else:
        ranked, ids = torch.sort(adjusted / temperature, descending=True, stable=True)
    if top_p < 1:
        cumulative = ranked.softmax(-1).cumsum(-1)
        ranked[1:] = ranked[1:].masked_fill(cumulative[:-1] > top_p, -torch.inf)
    return raw, torch.zeros_like(raw).scatter(0, ids, ranked.softmax(-1))


def entropy(probabilities):
    return float(-torch.special.xlogy(probabilities, probabilities).sum())


@dataclass
class DecodeState:
    cache: object = None
    matrices: list = field(default_factory=list)
    prompt_length: int | None = None
    compact: bool = False
    prompt_position: int | None = None
    static_disabled: bool = False


class Observatory:
    def __init__(self, key="gpt2"):
        checkpoint = CHECKPOINTS[key]
        self.key = key
        self.device = device()
        try:
            location = Path(snapshot_download(checkpoint.model, revision=checkpoint.revision, local_files_only=True))
        except LocalEntryNotFoundError:
            location = None
        if location is None or not all((location / name).is_file() for name in
                                       ("model.safetensors", "tokenizer.json", "config.json", "tokenizer_config.json", "generation_config.json")):
            location = Path(snapshot_download(checkpoint.model, revision=checkpoint.revision,
                                              allow_patterns=["*.json", "*.txt", "*.safetensors"], max_workers=3))
        self.tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            location, attn_implementation="eager", local_files_only=True,
            use_safetensors=True, dtype=torch.bfloat16 if checkpoint.chat else torch.float32,
        ).eval()
        self.adapter = ADAPTERS[key](self.model)
        config = self.model.generation_config
        ends = config.eos_token_id
        self.end_ids = set(ends if isinstance(ends, list) else [ends])
        self.end_ids.add(self.tokenizer.eos_token_id)
        self.banned = tuple(set(self.tokenizer.all_special_ids) - self.end_ids) if checkpoint.chat else ()
        self.info = {
            **self.adapter.information(), "key": key, "model": checkpoint.model, "chat": checkpoint.chat,
            "label": checkpoint.label, "revision": checkpoint.revision,
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "weightBytes": sum(p.numel() * p.element_size() for p in self.model.parameters()),
        }
        self.info["traceContext"] = min(self.info["context"], MAX_TRACE_CONTEXT)
        self.lock = Lock()
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        try:
            self.model.to(self.device)
            self._probe()
        except (RuntimeError, NotImplementedError):
            if self.device == "cpu":
                raise
            self._cpu()
            self._probe()

    def _cpu(self):
        former = self.device
        self.model.to("cpu")
        self.device = "cpu"
        clear_cache(former)
        torch.set_num_threads(min(6, os.cpu_count() or 1))

    @torch.inference_mode()
    def _probe(self):
        out = self.model(torch.tensor([[5, 6]], device=self.device), output_attentions=True, logits_to_keep=1)
        if not out.attentions or any(weights is None for weights in out.attentions):
            raise RuntimeError(f"{self.info['label']} did not return attention weights with eager attention.")
        if not torch.isfinite(out.logits).all():
            raise RuntimeError(f"{self.info['label']} returned non-finite logits.")

    def metadata(self):
        return {**self.info, "device": self.device, "dtype": str(self.model.dtype).removeprefix("torch."),
                "memory": memory_usage(self.device)}

    def tokenize(self, prompt, limit, history=(), concise=False):
        if not prompt.strip():
            raise ValueError("Enter a prompt containing at least one visible character.")
        if len(prompt) > 16000:
            raise ValueError("Prompt exceeds the 16,000 character input limit.")
        available = self.info["traceContext"] - limit
        if self.info["chat"]:
            messages = [dict(item) for item in history]
            if len(messages) % 2 or any(m["role"] != ("user" if i % 2 == 0 else "assistant")
                                        for i, m in enumerate(messages)):
                raise ValueError("Chat history must contain alternating user and assistant turns.")
            messages.append({"role": "user", "content": prompt})
            system = [{"role": "system", "content": "Answer directly and accurately in one or two concise sentences unless the user requests a different format."}] if concise else []
            while True:
                ids = self.tokenizer.apply_chat_template([*system, *messages], tokenize=True, add_generation_prompt=True)
                if len(ids) <= available or len(messages) == 1:
                    break
                del messages[:2]
        else:
            ids = self.tokenizer.encode(prompt, verbose=False)
        if len(ids) > available:
            raise ValueError(f"Prompt and generation must fit {self.info['traceContext']} positions in traced mode.")
        return ids

    def prompt_tokens(self, prompt, ids):
        text = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        if self.info["chat"]:
            text = text.rpartition("<|im_end|>")[0]
        begin = text.rfind(prompt)
        if begin < 0:
            return [{**self.token(i), "position": index} for index, i in enumerate(ids)]
        end = begin + len(prompt)
        serialization = self.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        encoded = self.tokenizer(serialization, add_special_tokens=False, return_offsets_mapping=True)
        if encoded.input_ids != ids:
            return [{**self.token(i), "position": index} for index, i in enumerate(ids)]
        return [{**self.token(ids[index]), "position": index} for index, (start, stop)
                in enumerate(encoded.offset_mapping) if stop > begin and start < end]

    def token(self, token_id):
        return {"id": token_id, "text": self.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)}

    def step(self, ids, state, settings, rng, cancelled):
        with self.lock:
            if cancelled.is_set():
                return None
            try:
                return self._step(ids, state, settings, rng)
            except (RuntimeError, NotImplementedError):
                if isinstance(state.cache, StaticCache):
                    state.cache = None
                    state.matrices.clear()
                    state.static_disabled = True
                    try:
                        return self._step(ids, state, settings, rng)
                    except (RuntimeError, NotImplementedError):
                        if self.device == "cpu":
                            raise
                elif self.device == "cpu":
                    raise
                state.cache = None
                state.matrices.clear()
                self._cpu()
                return self._step(ids, state, settings, rng)


    @torch.inference_mode()
    def _step(self, ids, state, settings, rng):
        if getattr(state.cache, "layers", None) and state.cache.layers[0].keys.device.type != self.device:
            state.cache = None
            state.matrices.clear()
        if state.prompt_length is None:
            state.prompt_length = len(ids)
        prefill = state.cache is None
        if prefill and self.key == "qwen" and self.device == "mps" and state.compact and not state.static_disabled:
            state.cache = StaticCache(config=self.model.config, max_cache_len=min(self.info["traceContext"], len(ids) + settings.limit))
        inputs = torch.tensor([ids if prefill else ids[-1:]], device=self.device)
        cache_position = torch.arange(len(ids) - inputs.shape[1], len(ids), device=self.device)
        snapshots = [dict() for _ in self.adapter.blocks]
        attentions = [None] * len(snapshots)
        position = {}
        sample_position = state.prompt_position if prefill and len(ids) == state.prompt_length else None
        hooks = self.adapter.hooks(snapshots, position, attentions, WINDOW, len(ids), sample_position)
        start = perf_counter()
        try:
            out = self.model(inputs, past_key_values=state.cache, use_cache=True,
                             output_hidden_states=True, logits_to_keep=1, cache_position=cache_position)
            if self.device == "mps":
                torch.mps.synchronize()
            elif self.device == "cuda":
                torch.cuda.synchronize()
        finally:
            for hook in hooks:
                hook.remove()
        latency = (perf_counter() - start) * 1000
        state.cache = out.past_key_values

        # Copy captured vectors together to avoid a host/device sync for each tensor.
        pos_vectors = {"embedding": out.hidden_states[0][0, -1], "normalized": out.hidden_states[-1][0, -1], **position}
        size = min(len(ids), WINDOW)
        telemetry = []
        for index, _ in enumerate(self.adapter.blocks):
            keys = state.cache.layers[index].keys[0, :, len(ids) - size:len(ids)]
            weights, row = attentions[index]
            telemetry.append({"weight": weights, "row": row, "keys": keys})
        groups = [pos_vectors, *snapshots, *telemetry]
        tensors = [tensor.reshape(-1) for group in groups for tensor in group.values()]
        flattened = torch.cat(tensors).cpu().float().numpy()
        cursor = 0
        profiles = []
        # Compute scores on the host from captured queries and actual cached keys.
        query_vectors = []
        position_vectors = {}
        for group_index, group in enumerate(groups):
            values = {}
            for name, tensor in group.items():
                end = cursor + tensor.numel()
                array = flattened[cursor:end]
                values[name] = profile(array, state.compact) if group_index <= len(snapshots) else array.reshape(tensor.shape)
                if group_index == 0 and name in {"cos", "sin"}:
                    position_vectors[name] = array
                if 1 <= group_index <= len(snapshots) and name == "q":
                    query_vectors.append(array)
                cursor = end
            profiles.append(values)
        embeddings = profiles[0]
        layers = profiles[1:len(snapshots) + 1]
        numerical = profiles[len(snapshots) + 1:]

        logits = out.logits[0, -1].float().cpu()
        raw, sampled = distribution(logits, settings.temperature, settings.top_k, settings.top_p, settings.greedy,
                                    settings.repetition_penalty, ids, self.banned)
        selected = int(torch.multinomial(sampled, 1, generator=rng))
        candidate_ids = set(raw.topk(10).indices.tolist() + sampled.topk(10).indices.tolist())
        candidate_ids = sorted({selected, *(i for i in candidate_ids if raw[i] > 0)},
                               key=lambda i: (-max(float(raw[i]), float(sampled[i])), i))
        candidates = [
            {**self.token(i), "raw": float(raw[i]), "sampled": float(sampled[i]), "logit": float(logits[i])}
            for i in candidate_ids
        ]
        offset = max(len(ids) - WINDOW, 0)
        matrices = []
        for index, layer in enumerate(layers):
            recent = numerical[index]["weight"]
            if recent.shape[1] == 1 and state.matrices:
                previous = state.matrices[index]
                drop = previous.shape[-1] + 1 - size
                matrix = np.zeros((recent.shape[0], size, size), dtype=np.float32)
                matrix[:, :-1, :-1] = previous[:, drop:, drop:]
                matrix[:, -1] = recent[:, 0]
            else:
                matrix = recent
            matrices.append(matrix)
            row = numerical[index]["row"]
            log_row = np.zeros_like(row)
            np.log(row, out=log_row, where=row > 0)
            if state.compact:
                # A uint16 represents p / 65535, enough precision for display while halving payload size.
                layer["attention"] = base64.b64encode(np.rint(matrix * 65535).astype("<u2").tobytes()).decode("ascii")
            else:
                layer["attention"] = pack(matrix)
            layer["headEntropy"] = (-np.sum(row * log_row, axis=-1)).tolist()
            scores = self.adapter.scores(self.adapter.blocks[index], query_vectors[index], numerical[index]["keys"],
                                         position_vectors, self.info["headWidth"], self.info["heads"], self.info["kvHeads"])
            layer["scores"] = pack(scores)
        state.matrices = matrices
        decoded = [*ids, selected]
        done = selected in self.end_ids
        if self.info["chat"]:
            decoded = decoded[state.prompt_length:]
        text = self.tokenizer.decode(decoded, skip_special_tokens=self.info["chat"], clean_up_tokenization_spaces=False)
        return {
            "modelKey": self.key, "layers": layers, "embedding": embeddings["embedding"], "offset": offset,
            "position": {key: value for key, value in embeddings.items() if key not in {"embedding", "normalized"}},
            "attentionEncoding": "u16" if state.compact else "f32",
            "window": [self.token(i) for i in ids[offset:]], "contextLength": len(ids),
            "promptEmbeddingPosition": sample_position,
            "normalized": embeddings["normalized"], "candidates": candidates, "selected": self.token(selected),
            "text": text, "done": done, "entropy": entropy(raw), "samplingEntropy": entropy(sampled),
            "latency": latency, "device": self.device,
        }


class ModelPool:
    """Keep one resident checkpoint. A lease holds it through a whole decode."""
    def __init__(self):
        self.condition = Condition()
        self.model = None
        self.leases = 0

    def acquire(self, key, cancelled=None):
        with self.condition:
            while self.leases and (not self.model or self.model.key != key):
                if cancelled is not None and cancelled.is_set():
                    return None
                self.condition.wait(.2)
            if cancelled is not None and cancelled.is_set():
                return None
            if self.model is None or self.model.key != key:
                if self.model is not None:
                    former = self.model.device
                    self.model = None
                    gc.collect()
                    clear_cache(former)
                self.model = Observatory(key)
            self.leases += 1
            return self.model

    def release(self):
        with self.condition:
            self.leases -= 1
            self.condition.notify_all()

    def inspect(self, key, cancelled=None):
        model = self.acquire(key, cancelled)
        if model is None:
            return None
        try:
            return model.metadata()
        finally:
            self.release()


POOL = ModelPool()


def get_observatory(key="gpt2"):
    model = POOL.acquire(key)
    POOL.release()
    return model
