"""Eager-only bridge from SGLang paged GQA to fa4_sparse contiguous tensors."""

import inspect
import sys
import torch
from sglang.kernels.ops.attention import (
    decode_attention as dec,
    extend_attention as ext,
)
from .online import attention


def wrap(fn, prefill):
    signature = inspect.signature(fn)
    count = 0

    def run(*args, **kwargs):
        nonlocal count
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        x = bound.arguments
        q = x["q_extend" if prefill else "q"]
        out = x["o_extend" if prefill else "o"]
        k, v = x["k_buffer"], x["v_buffer"]
        if not (
            k.dtype == v.dtype == torch.float8_e4m3fn
            and q.shape[1:] == (24, 256)
            and k.shape[1:] == (4, 256)
            and not x.get("logit_cap")
            and not x.get("has_mla")
            and x.get("custom_mask") is None
            and x.get("score_mod") is None
            and x.get("sinks") is None
            and x.get("sliding_window_size", -1) <= 0
            and x.get("is_causal", True)
            and x.get("lse_extend") is None
            and not x.get("skip_prefix")
            and not x.get("skip_extend")
        ):
            return fn(*args, **kwargs)
        ptr = x["kv_indptr"].tolist()
        qi = x["qo_indptr"].tolist() if prefill else range(len(q) + 1)
        ks, vs = float(x["k_scale"]), float(x["v_scale"])

        def scale(s):
            return torch.full((1, 4), s, dtype=torch.float32, device=q.device)

        for i in range(len(qi) - 1):
            start, end = qi[i : i + 2]
            if start == end:
                continue
            ids = x["kv_indices"][ptr[i] : ptr[i + 1]].long()

            def gather(buf, name, s):
                raw = buf.view(torch.uint8).index_select(0, ids)
                if prefill:
                    new = (
                        (x[name][start:end].float() / s).to(buf.dtype).view(torch.uint8)
                    )
                    raw = torch.cat((raw, new), dim=0)
                return raw.view(buf.dtype).unsqueeze(0)

            kk = gather(k, "k_extend", ks)
            vv = gather(v, "v_extend", vs)
            qq = q[start:end].to(k.dtype).contiguous().unsqueeze(0)
            y, _ = attention(
                qq,
                kk,
                vv,
                causal=True,
                sparse=True,
                native=True,
                q_descale=scale((x["sm_scale"] or 1 / 16) * 16),
                k_descale=scale(ks),
                v_descale=scale(vs),
            )
            out[start:end].copy_(y[0])
            count += 1
            if count in (1, 16, 32, 64, 128):
                print(
                    "fa4_sparse",
                    "prefill" if prefill else "decode",
                    count,
                    qq.shape,
                    kk.shape,
                    qq.dtype,
                    ks,
                    vs,
                    file=sys.stderr,
                    flush=True,
                )

    return run


def install():
    dec.decode_attention_fwd = wrap(dec.decode_attention_fwd, False)
    ext.extend_attention_fwd = wrap(ext.extend_attention_fwd, True)
