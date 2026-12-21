"""Opt-in adapter for the installed SGLang Triton backend."""

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention import decode_attention as ops
from sglang.kernels.ops.attention import extend_attention as ext
import os

if os.getenv("TRITONM_IMPL", "native") == "native":
    from .native import stage, _stage, can_async_copy

    TILE = 128
else:
    from .kernel import stage, _stage

    TILE = 16
import sys

dense = ops.decode_attention_fwd
calls = 0
TUNE_DECODE = os.getenv("TRITONM_TUNE_DECODE", "0") == "1"
WIDE = os.getenv("TRITONM_WIDE_DECODE") == "1"
BALANCED = os.getenv("Q38_BALANCED_DECODE") == "1"
REQUIRE_FP8 = os.getenv("Q38_REQUIRE_SPARSE_FP8") == "1"


def _supported_kv(q, k, v, ks, vs):
    if k.dtype == v.dtype == torch.float8_e4m3fn:
        return True
    return (
        TILE == 128
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and isinstance(ks, (int, float))
        and isinstance(vs, (int, float))
        and ks == vs == 1.0
    )


def decode_attention_fwd(
    q,
    k_buffer,
    v_buffer,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale,
    k_scale,
    v_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    has_mla=False,
    use_pdl=False,
    page_size=1,
    score_mod=None,
    aux_tensors=None,
    **kwargs
):
    global calls
    k, v = k_buffer, v_buffer
    supported = (
        q.is_cuda
        and q.ndim == 3
        and k.ndim == 3
        and v.shape == k.shape
        and _supported_kv(q, k, v, k_scale, v_scale)
        and q.dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        and q.shape[-1] == k.shape[-1] == 256
        and q.stride(-1) == 1
        and k.stride()[-2:] == v.stride()[-2:] == (256, 1)
        and q.shape[1] % k.shape[1] == 0
        and 1 < q.shape[1] // k.shape[1] <= 16
        and attn_logits.shape[1:] == (q.shape[1], max_kv_splits, 256)
        and attn_lse.shape[1:] == attn_logits.shape[1:3]
        and all(
            x.is_contiguous()
            for x in (attn_logits, attn_lse, kv_indptr, kv_indices, num_kv_splits)
        )
        and not logit_cap
        and sinks is None
        and xai_temperature_len <= 0
        and not has_mla
        and score_mod is None
        and aux_tensors is None
        and isinstance(k_scale, (int, float))
        and isinstance(v_scale, (int, float))
        and torch.cuda.get_device_capability(q.device) == (10, 0)
    )
    if (
        REQUIRE_FP8
        and q.shape[1:] == (24, 256)
        and (not supported or TILE != 128 or k.dtype != torch.float8_e4m3fn)
    ):
        raise RuntimeError("Qwen decode requires native tritonm sparse FP8")
    if not supported:
        return dense(
            q,
            k,
            v,
            o,
            kv_indptr,
            kv_indices,
            attn_logits,
            attn_lse,
            num_kv_splits,
            max_kv_splits,
            sm_scale,
            k_scale,
            v_scale,
            logit_cap,
            sinks,
            xai_temperature_len,
            has_mla,
            use_pdl,
            page_size,
            score_mod,
            aux_tensors,
            **kwargs,
        )
    if calls == 0:
        print(
            "tritonm sparse decode",
            q.shape,
            k.dtype,
            "page",
            page_size,
            "scales",
            k_scale,
            v_scale,
            file=sys.stderr,
            flush=True,
        )
    calls += 1
    if (
        TUNE_DECODE
        and TILE == 128
        and q.shape[1:] == (24, 256)
        and k.shape[1] == 4
        and 0 < len(q) <= 16
        and o.stride(-1) == 1
    ):
        from .split import decode

        return decode(
            stage,
            q,
            k,
            v,
            kv_indptr,
            kv_indices,
            o,
            attn_logits,
            attn_lse,
            sm_scale * k_scale,
            v_scale,
        )
    options = {}
    if (
        (BALANCED or WIDE)
        and TILE == 128
        and 32 <= len(q) <= 64
        and q.shape[1:] == (24, 256)
        and k.shape[1] == 4
    ):
        options["balanced"] = True
        options["wide"] = WIDE
        if calls == 1:
            print(
                "Q38 balanced decode tritonm",
                q.shape,
                "wide",
                WIDE,
                "splits",
                max_kv_splits,
                file=sys.stderr,
                flush=True,
            )
    stage(
        q,
        k,
        v,
        kv_indptr,
        kv_indices,
        attn_logits,
        attn_lse,
        num_kv_splits,
        sm_scale * k_scale,
        **options,
    )
    ops._decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_scale,
        v,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        use_pdl=False,
    )


def install():
    ops.decode_attention_fwd = decode_attention_fwd
    ext.extend_attention_fwd = extend_attention_fwd


dense_extend = ext.extend_attention_fwd
prefills = 0


@triton.jit
def _quantize_kv(K, V, K8, V8, N, ks, vs, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    k = tl.load(K + i, mask, 0.0).to(tl.float32) / ks
    v = tl.load(V + i, mask, 0.0).to(tl.float32) / vs
    tl.store(K8 + i, k.to(tl.float8e4nv), mask)
    tl.store(V8 + i, v.to(tl.float8e4nv), mask)


def extend_attention_fwd(
    q_extend,
    k_extend,
    v_extend,
    o_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    k_scale,
    v_scale,
    sm_scale=None,
    logit_cap=0.0,
    skip_prefix_custom_mask=True,
    sliding_window_size=-1,
    sinks=None,
    window_kv_offsets=None,
    xai_temperature_len=-1,
    lse_extend=None,
    skip_prefix=False,
    skip_extend=False,
    page_size=1,
    score_mod=None,
    aux_tensors=None,
    extend_seq_lens_cpu=None,
    identity_kv_indices=False,
):
    global prefills
    args = locals().copy()
    q, k, v, o = q_extend, k_extend, v_extend, o_extend
    kb, vb = k_buffer, v_buffer
    strict = REQUIRE_FP8 and q.shape[1:] == (24, 256)
    if strict and (TILE != 128 or kb.dtype != torch.float8_e4m3fn):
        raise RuntimeError("Qwen prefill requires native tritonm sparse FP8")
    if not (
        q.is_cuda
        and q.ndim == 3
        and q.shape[-1] == 256
        and kb.ndim == 3
        and _supported_kv(q, kb, vb, k_scale, v_scale)
        and kb.shape == vb.shape
        and kb.shape[-1] == 256
        and k is not None
        and v is not None
        and k.shape == v.shape == (q.shape[0], *kb.shape[1:])
        and k.dtype == v.dtype == q.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.stride(-1) == 1
        and kb.stride()[-2:] == vb.stride()[-2:] == (256, 1)
        and q.shape[1] % kb.shape[1] == 0
        and q.shape[1] > kb.shape[1]
        and kv_indices is not None
        and kv_indptr is not None
        and all(x.is_contiguous() for x in (o, k, v, kv_indices, kv_indptr, qo_indptr))
        and is_causal
        and custom_mask is None
        and not logit_cap
        and sliding_window_size <= 0
        and sinks is None
        and xai_temperature_len <= 0
        and lse_extend is None
        and not skip_prefix
        and not skip_extend
        and score_mod is None
        and aux_tensors is None
        and not identity_kv_indices
        and max_len_extend > 0
        and isinstance(k_scale, (int, float))
        and isinstance(v_scale, (int, float))
        and torch.cuda.get_device_capability(q.device) == (10, 0)
    ):
        if strict:
            raise RuntimeError("Qwen prefill would fall back to dense Triton")
        return dense_extend(**args)
    if prefills == 0:
        print("tritonm sparse prefill", q.shape, kb.dtype, file=sys.stderr, flush=True)
    prefills += 1
    if TILE == 128 and kb.dtype == torch.float8_e4m3fn:
        # Quantize each new token once across all heads and query tiles.
        # Match the native kernel's saturating E4M3 conversion, even for outliers.
        k8, v8 = torch.empty_like(k, dtype=kb.dtype), torch.empty_like(
            v, dtype=vb.dtype
        )
        _quantize_kv[(triton.cdiv(k.numel(), 2048),)](
            k, v, k8, v8, k.numel(), float(k_scale), float(v_scale), 2048
        )
        k, v = k8, v8
    launch_options = {}
    if TILE == 128:
        launch_options["ASYNC"] = can_async_copy(kb, vb) and can_async_copy(k, v)
    nh = q.shape[1]
    _stage[(qo_indptr.numel() - 1, nh, (max_len_extend + TILE - 1) // TILE)](
        q,
        kb,
        vb,
        kv_indptr,
        kv_indices,
        o,
        None,
        None,
        float((1 / 16 if sm_scale is None else sm_scale) * k_scale),
        q.stride(0),
        q.stride(1),
        kb.stride(0),
        vb.stride(0),
        nh,
        nh // kb.shape[1],
        256,
        1,
        qo_indptr,
        k,
        v,
        float(k_scale),
        float(v_scale),
        True,
        num_warps=8,
        num_stages=1,
        maxnreg=(255 if kb.dtype == torch.bfloat16 else 248) if TILE == 128 else 232,
        **launch_options,
    )
