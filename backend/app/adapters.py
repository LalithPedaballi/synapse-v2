"""Module-level instrumentation for the two pinned decoder architectures."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Checkpoint:
    key: str
    model: str
    revision: str
    label: str
    chat: bool


GPT2 = Checkpoint("gpt2", "openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e", "GPT-2 Research Mode", False)
QWEN = Checkpoint("qwen", "Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306", "Qwen Chat Mode", True)
CHECKPOINTS = {checkpoint.key: checkpoint for checkpoint in (GPT2, QWEN)}


def last(tensor):
    return tensor[0, -1].detach().clone()


class DecoderAdapter:
    def __init__(self, model):
        self.model = model
        self.config = model.config

    def information(self):
        config = self.config
        return {
            "blocks": config.num_hidden_layers, "heads": config.num_attention_heads,
            "kvHeads": getattr(config, "num_key_value_heads", config.num_attention_heads),
            "width": config.hidden_size,
            "headWidth": getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
            "intermediate": self.intermediate, "vocabulary": config.vocab_size,
            "context": config.max_position_embeddings, "normalization": self.normalization,
            "activation": self.activation, "positionEncoding": self.position_encoding,
        }

    def hooks(self, snapshots, position, attentions, window, length, prompt_position):
        handles = []

        def output(module, target, name):
            def hook(_module, _args, value):
                target[name] = last(value[0] if isinstance(value, tuple) else value)
            handles.append(module.register_forward_hook(hook))

        def input_to(module, target, name):
            def hook(_module, args):
                target[name] = last(args[0])
            handles.append(module.register_forward_pre_hook(hook))

        def attention(module, index):
            def hook(_module, _args, value):
                weights = value[1][0].detach()
                # Clone slices so the full eager matrix can be released after this layer.
                attentions[index] = (weights[:, -window:, max(0, length - window):length].clone(), weights[:, -1, :length].clone())
            handles.append(module.register_forward_hook(hook))

        def embed(_module, _args, value):
            position["token"] = last(value)
            if prompt_position is not None:
                position["prompt"] = value[0, prompt_position].detach().clone()
        handles.append(self.embedding.register_forward_hook(embed))

        def encode_position(_module, _args, value):
            if isinstance(value, tuple):
                position["cos"] = last(value[0])
                position["sin"] = last(value[1])
            else:
                position["learned"] = last(value)
        handles.append(self.position.register_forward_hook(encode_position))

        for index, (block, samples) in enumerate(zip(self.blocks, snapshots)):
            attn, norm1, norm2, projection = self.attention_modules(block)
            input_to(block, samples, "input")
            output(norm1, samples, "ln_1")
            output(attn, samples, "attn")
            attention(attn, index)
            input_to(projection, samples, "heads")
            input_to(norm2, samples, "residualAttention")
            output(norm2, samples, "ln_2")
            output(block.mlp, samples, "mlp")
            output(block, samples, "residual")
            self.layer_hooks(block, samples, output, input_to, handles)
        return handles

    def scores(self, block, query, keys, position, head_width, heads, kv_heads):
        query = query.reshape(heads, head_width)
        query = self.position_query(query, position)
        expanded_keys = np.repeat(keys, heads // kv_heads, axis=0)
        return np.einsum("hd,htd->ht", query, expanded_keys) * self.scaling(block, head_width)

    def position_query(self, query, _position):
        return query


class GPT2Adapter(DecoderAdapter):
    normalization = "LayerNorm"
    activation = "GELU"
    position_encoding = "Learned absolute"

    def __init__(self, model):
        super().__init__(model)
        self.blocks = model.transformer.h
        self.embedding = model.transformer.wte
        self.position = model.transformer.wpe
        self.intermediate = self.config.n_inner or self.config.hidden_size * 4

    @staticmethod
    def attention_modules(block):
        return block.attn, block.ln_1, block.ln_2, block.attn.c_proj

    @staticmethod
    def layer_hooks(block, target, output, _input_to, handles):
        def qkv(_module, _args, value):
            target.update(zip(("q", "k", "v"), last(value).chunk(3)))
        handles.append(block.attn.c_attn.register_forward_hook(qkv))
        output(block.mlp.c_fc, target, "expand")
        output(block.mlp.act, target, "mlp.act")

    @staticmethod
    def scaling(block, head_width):
        scale = head_width ** -0.5 if block.attn.scale_attn_weights else 1
        return scale / (block.attn.layer_idx + 1) if block.attn.scale_attn_by_inverse_layer_idx else scale


class QwenAdapter(DecoderAdapter):
    normalization = "RMSNorm"
    activation = "SwiGLU"
    position_encoding = "Rotary (RoPE)"

    def __init__(self, model):
        super().__init__(model)
        self.blocks = model.model.layers
        self.embedding = model.model.embed_tokens
        self.position = model.model.rotary_emb
        self.intermediate = self.config.intermediate_size

    @staticmethod
    def attention_modules(block):
        return block.self_attn, block.input_layernorm, block.post_attention_layernorm, block.self_attn.o_proj

    @staticmethod
    def layer_hooks(block, target, output, input_to, _handles):
        for name in ("q", "k", "v"):
            output(getattr(block.self_attn, name + "_proj"), target, name)
        output(block.mlp.gate_proj, target, "gate")
        output(block.mlp.up_proj, target, "expand")
        output(block.mlp.act_fn, target, "gateActivation")
        input_to(block.mlp.down_proj, target, "mlp.act")

    @staticmethod
    def position_query(query, position):
        half = query.shape[-1] // 2
        rotated = np.concatenate((-query[:, half:], query[:, :half]), axis=-1)
        return query * position["cos"] + rotated * position["sin"]

    @staticmethod
    def scaling(block, _head_width):
        return block.self_attn.scaling


ADAPTERS = {"gpt2": GPT2Adapter, "qwen": QwenAdapter}
