"""Experimental request-local CUDA graph replay for single-token FA2 screening.

Supports single-request, unpadded, text-only greedy decoding on the validated
FA2/Transformers versions. Prefill and screening policy remain unchanged.
"""

import time
from contextlib import ExitStack
from unittest.mock import patch

import torch
from flash_attn import flash_attn_with_kvcache
from transformers.cache_utils import DynamicCache, DynamicLayer
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb


class DecodeGraph:
    def __init__(self, text):
        self.text = text
        self.graph = None
        self.buffers = []
        self.bucket = 0
        self.captures = 0
        self.replays = 0
        self.setup_ms = 0.0
        self.original = text.forward

    def release_graph(self):
        if self.graph is not None:
            torch.cuda.synchronize()
            self.output = None
            self.graph.reset()
            self.graph = None
            self.emb = self.pos = self.length = None
        self.buffers.clear()

    def capture(self, cache, emb, pos, n, bucket):
        t = time.perf_counter()
        self.release_graph()
        self.bucket = bucket
        # Replace each cache layer's backing separately; avoid duplicating
        # the complete prefill cache at peak. Keep original head-major layout.
        for layer in cache.layers:
            assert type(layer) is DynamicLayer
            k, v = layer.keys, layer.values
            assert k.shape == v.shape == (1, 8, n, 128)
            assert k.dtype == v.dtype == torch.bfloat16
            kb = k.new_zeros((1, 8, bucket, 128))
            vb = v.new_zeros((1, 8, bucket, 128))
            kb[:, :, :n].copy_(k)
            vb[:, :, :n].copy_(v)
            layer.keys, layer.values = kb[:, :, :n], vb[:, :, :n]
            self.buffers.append((kb, vb))
        self.emb = emb.clone()
        self.pos = pos.clone()
        self.length = torch.tensor([n], device=emb.device, dtype=torch.int32)

        def replacement(attn, kb, vb):
            def forward(hidden_states, position_embeddings, attention_mask=None, **kw):
                shape = (*hidden_states.shape[:-1], -1, attn.head_dim)
                q = attn.q_norm(attn.q_proj(hidden_states).view(shape)).transpose(1, 2)
                k = attn.k_norm(attn.k_proj(hidden_states).view(shape)).transpose(1, 2)
                v = attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
                index = self.length.to(torch.long)
                kb.index_copy_(2, index, k)
                vb.index_copy_(2, index, v)
                out = flash_attn_with_kvcache(
                    q.transpose(1, 2), kb.transpose(1, 2), vb.transpose(1, 2),
                    cache_seqlens=self.length + 1, causal=True,
                    softmax_scale=attn.scaling)
                return attn.o_proj(out.reshape(1, 1, -1).contiguous()), None
            return forward

        def decode():
            x = self.emb
            rope = self.text.rotary_emb(x, self.pos)
            for layer in self.text.layers:
                x = layer(x, attention_mask=None,
                          position_ids=self.pos[0],
                          position_embeddings=rope,
                          past_key_values=cache,
                          cache_position=self.length.to(torch.long))
            return self.text.norm(x)

        with ExitStack() as stack:
            for layer, (kb, vb) in zip(self.text.layers, self.buffers):
                attn = layer.self_attn
                assert attn.head_dim == 128 and not attn.training
                stack.enter_context(patch.object(attn, "forward", replacement(attn, kb, vb)))
            # One shared non-default execution stream for BOTH benchmark modes.
            # New streams per bucket can retain per-stream cuBLAS workspaces.
            stream = torch.cuda.current_stream()
            assert stream != torch.cuda.default_stream()
            decode()  # warmup writes the same logical slot as replay
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = decode()
        self.captures += 1
        self.setup_ms += (time.perf_counter() - t) * 1000

    def forward(self, input_ids=None, attention_mask=None, position_ids=None,
                past_key_values=None, inputs_embeds=None, use_cache=None,
                cache_position=None, visual_pos_masks=None, deepstack_visual_embeds=None,
                **kwargs):
        seq = inputs_embeds if inputs_embeds is not None else input_ids
        # Prefill is entirely original. The graph is used only for the
        # known single-token, non-packed, text-only screening request.
        if seq is None or seq.shape[:2] != (1, 1) or past_key_values is None:
            return self.original(input_ids=input_ids, attention_mask=attention_mask,
                position_ids=position_ids, past_key_values=past_key_values,
                inputs_embeds=inputs_embeds, use_cache=use_cache,
                cache_position=cache_position, visual_pos_masks=visual_pos_masks,
                deepstack_visual_embeds=deepstack_visual_embeds, **kwargs)
        assert type(past_key_values) is DynamicCache
        assert visual_pos_masks is None and deepstack_visual_embeds is None
        assert kwargs.get("cu_seqlens") is None
        assert not kwargs.get("output_attentions") and not kwargs.get("output_hidden_states")
        n = past_key_values.get_seq_length()
        assert isinstance(n, int) and n > 0
        if attention_mask is not None:
            assert attention_mask.ndim == 2 and attention_mask.shape == (1, n+1)
            assert bool((attention_mask == 1).all()), "Only unpadded decode supported"
        emb = inputs_embeds if inputs_embeds is not None else self.text.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(n, n+1, device=emb.device)
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, 1, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(3, 1, -1)
        if position_ids.shape == (4, 1, 1):
            position_ids = position_ids[1:]
        assert position_ids.shape == (3, 1, 1)
        bucket = ((n+1+127)//128)*128
        if self.graph is None or bucket != self.bucket:
            self.capture(past_key_values, emb, position_ids, n, bucket)
        self.emb.copy_(emb)
        self.pos.copy_(position_ids)
        self.length.fill_(n)
        self.graph.replay()
        self.replays += 1
        # HF continues using its original logical DynamicCache lengths.
        for layer, (kb, vb) in zip(past_key_values.layers, self.buffers):
            layer.keys, layer.values = kb[:, :, :n+1], vb[:, :, :n+1]
        return BaseModelOutputWithPast(last_hidden_state=self.output, past_key_values=past_key_values)


def eligible_screening_model(hf, device):
    """Conservative allow-list for the configuration tested end-to-end."""
    import flash_attn
    import transformers

    if not __debug__:
        return False
    if flash_attn.__version__ != "2.8.3" or transformers.__version__ != "5.5.0":
        return False
    if torch.__version__.split("+")[0] != "2.13.0":
        return False
    if device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(device) not in ((8, 0), (8, 6)):
        return False
    if hf.training:
        return False
    text = hf.model.language_model
    parameter = next(text.parameters())
    if parameter.device != device or parameter.dtype != torch.bfloat16:
        return False
    if text.training or text.config._attn_implementation != "flash_attention_2":
        return False
    if len(text.layers) != 36 or getattr(text.config, "num_key_value_heads", None) != 8:
        return False
    if any(layer.self_attn.head_dim != 128 or layer.self_attn.training for layer in text.layers):
        return False
    config = hf.generation_config
    if getattr(config, "cache_implementation", None) not in (None, "dynamic"):
        return False
    if getattr(config, "use_cache", None) is False:
        return False
    if getattr(config, "num_beams", 1) not in (None, 1) or getattr(config, "num_return_sequences", 1) not in (None, 1):
        return False
    if (getattr(config, "output_attentions", False) or getattr(config, "output_hidden_states", False)
            or getattr(config, "return_dict_in_generate", False)):
        return False
    return not torch.cuda.is_current_stream_capturing()


def _eligible(hf, inputs):
    ids = inputs.get("input_ids")
    mask = inputs.get("attention_mask")
    if not isinstance(ids, torch.Tensor) or not ids.is_cuda:
        return False
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] <= 1:
        return False
    if set(inputs.keys()) - {"input_ids", "attention_mask"}:
        return False
    if mask is not None and (mask.shape != ids.shape or not bool((mask == 1).all())):
        return False
    return not torch.is_grad_enabled() and eligible_screening_model(hf, ids.device)


def request_stream(encoder, device):
    """Reuse one non-default execution stream per encoder and device."""
    stream = getattr(encoder, "_screening_graph_stream", None)
    if stream is None or stream.device != device:
        stream = torch.cuda.Stream(device=device)
        encoder._screening_graph_stream = stream
    return stream


def generate_screening(encoder, inputs, **generation_kwargs):
    """Run the unchanged greedy generation, optionally replaying its decoder.

    An unsupported configuration uses the original generation. Errors once
    replay is selected propagate to screen_text's existing fail-closed handler.
    Opt-in is intended for single-request, non-concurrent model use.
    """
    hf = encoder.hf_module
    encoder._last_screening_graph_stats = None
    if not _eligible(hf, inputs):
        return hf.generate(**inputs, **generation_kwargs)

    device = inputs["input_ids"].device
    with torch.cuda.device(device):
        current = torch.cuda.current_stream(device)
        stream = current
        if current == torch.cuda.default_stream(device):
            # Reuse one stream per encoder; avoid a new cuBLAS workspace per request.
            stream = request_stream(encoder, device)
            stream.wait_stream(current)
        try:
            with torch.cuda.stream(stream):
                text = hf.model.language_model
                graph = DecodeGraph(text)
                try:
                    # Single-token replay uses native FA2 KV-cache attention,
                    # so HF's packed-position predicate is not called.
                    with patch.object(text, "forward", graph.forward):
                        return hf.generate(**inputs, **generation_kwargs)
                finally:
                    encoder._last_screening_graph_stats = (graph.captures, graph.replays, graph.setup_ms)
                    graph.release_graph()
        finally:
            if stream != current:
                current.wait_stream(stream)
