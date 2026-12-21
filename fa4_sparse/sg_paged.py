"""Scoped to the local launcher. Keep the original SGLang KV write and scheduler."""

import os
import torch
from .paged import paged


def install():
    from sglang.kernels.ops.attention import flash_attention_v4 as fa
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    original = fa.flash_attn_with_kvcache
    prepare = FlashAttentionBackend.prepare_paged_mha_query
    seen = set()
    mode = os.getenv("FA4_SPARSE_SPLIT_KV", "0")
    split = "auto" if mode == "auto" else mode == "1"
    scheduled = os.getenv("Q38_FA4_LOOKAHEAD") == "1"
    balanced = scheduled or os.getenv("Q38_BALANCED_DECODE") == "1"
    require_fp8 = os.getenv("Q38_REQUIRE_SPARSE_FP8") == "1"

    def query(
        self, q, q_rope, k_rope, layer, *, logical_batch_size, kv_head_num, is_prefill
    ):
        if (
            self.fa_impl_ver == 4
            and self.kv_cache_dtype == torch.float8_e4m3fn
            and layer.head_dim == 256
            and layer.tp_q_head_num == 24
            and kv_head_num == 4
            and q_rope is None
            and k_rope is None
        ):
            # Use checkpoint scales for both prefill and decode. Omit unit
            # factors without inspecting device data during graph capture.
            ks = vs = None
            if layer.k_scale is not None and (
                layer.k_scale_float != 1.0 or layer.v_scale_float != 1.0
            ):
                ks = layer.k_scale.expand(logical_batch_size, 4).contiguous()
                vs = layer.v_scale.expand(logical_batch_size, 4).contiguous()
            return q, None, None, ks, vs
        return prepare(
            self,
            q,
            q_rope,
            k_rope,
            layer,
            logical_batch_size=logical_batch_size,
            kv_head_num=kv_head_num,
            is_prefill=is_prefill,
        )

    def forward(q, k_cache, v_cache, **kw):
        strict = require_fp8 and q.shape[1:] == (24, 256)
        if strict and k_cache.dtype != torch.float8_e4m3fn:
            raise RuntimeError("Qwen paged FA4_sparse requires FP8 KV")
        if not (
            q.shape[1:] == (24, 256)
            and k_cache.shape[1:] == (128, 4, 256)
            and k_cache.dtype == v_cache.dtype
            and (
                k_cache.dtype == torch.float8_e4m3fn
                or (
                    k_cache.dtype == q.dtype == torch.bfloat16
                    and kw.get("k_descale") is None
                    and kw.get("v_descale") is None
                )
            )
            and kw.get("causal")
            and kw.get("page_table") is not None
            and kw.get("cu_seqlens_q") is not None
            and kw.get("cache_seqlens") is not None
            and not kw.get("softcap")
            and not kw.get("return_softmax_lse")
            and kw.get("window_size") == (-1, -1)
            and all(
                kw.get(name) is None
                for name in (
                    "k",
                    "v",
                    "qv",
                    "sinks",
                    "score_mod",
                    "q_descale",
                    "rel_bias",
                    "cache_leftpad",
                    "cache_batch_idx",
                )
            )
        ):
            if strict:
                raise RuntimeError("Qwen attention would fall back to dense FA4")
            return original(q, k_cache, v_cache, **kw)
        maxq = kw["max_seqlen_q"]
        phase = "decode" if maxq == 1 else "prefill"
        key = (
            phase,
            torch.cuda.is_current_stream_capturing(),
            len(q) if phase == "decode" else 0,
        )
        if key not in seen:
            print(
                "fa4_sparse paged",
                phase,
                q.shape,
                k_cache.shape,
                k_cache.dtype,
                kw["page_table"].shape,
                "graph",
                torch.cuda.is_current_stream_capturing(),
                flush=True,
            )
            seen.add(key)
        if (
            balanced
            and maxq == 1
            and 32 <= len(q) <= 64
            and len(q) == len(kw["page_table"])
            and kw["page_table"].shape[1] >= 32
            and kw["page_table"].stride(1) == 1
            and kw["cache_seqlens"].is_contiguous()
            and q.stride(-1) == 1
            and kw.get("k_descale") is None
            and kw.get("v_descale") is None
            and (kw.get("out") is None or kw["out"].is_contiguous())
        ):
            from .balanced import decode

            if "balanced" not in seen:
                print(
                    "Q38 balanced decode fa4_sparse",
                    q.shape,
                    "scheduled",
                    scheduled,
                    flush=True,
                )
                seen.add("balanced")
            out = kw.get("out")
            if out is None:
                out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
            return decode(
                q,
                k_cache,
                v_cache,
                kw["page_table"],
                kw["cache_seqlens"],
                out,
                kw["softmax_scale"],
                scheduled=scheduled,
            )
        return paged(
            q,
            k_cache,
            v_cache,
            kw["page_table"],
            kw["cache_seqlens"],
            kw["cu_seqlens_q"],
            maxq,
            kw["softmax_scale"],
            kw.get("out"),
            kw.get("k_descale"),
            kw.get("v_descale"),
            split=split,
        )

    FlashAttentionBackend.prepare_paged_mha_query = query
    fa.flash_attn_with_kvcache = forward
