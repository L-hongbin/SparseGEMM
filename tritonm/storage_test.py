"""Check the scalar-load path for shifted KV buffers and saturating FP8 casts."""

import torch
from . import backend
from .test import inputs


def shifted(t):
    storage = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
    return storage[1:].view_as(t).copy_(t)


def check(kv_dtype=torch.float8_e4m3fn):
    torch.manual_seed(133)
    args = list(inputs([129, 65], [2, 1], 2, kv_dtype=kv_dtype))
    _, k, v, o, ptr, idx = args[:6]
    before = backend.calls, backend.prefills
    backend.decode_attention_fwd(*args)
    ref = o.clone()
    args[1:3] = shifted(k), shifted(v)
    backend.decode_attention_fwd(*args)
    assert torch.equal(o, ref)

    q = torch.randn(33, 24, 256, device=k.device, dtype=o.dtype)
    x, y = [torch.randn(33, 4, 256, device=k.device, dtype=o.dtype) for _ in range(2)]
    x[0, :, 0], y[0, :, 0] = 1024, -1024
    cu = torch.tensor([0, 16, 33], device=k.device, dtype=ptr.dtype)

    def prefill(kv, x=x, y=y):
        out = torch.empty_like(q)
        backend.extend_attention_fwd(
            q, x, y, out, *kv, cu, ptr, idx, None, True, None, 17, *args[-2:]
        )
        return out

    ref = prefill((k, v))
    assert torch.isfinite(ref).all()
    assert torch.equal(ref, prefill(args[1:3]))
    assert (backend.calls - 2, backend.prefills - 2) == before
    print("Unaligned decode and prefill agree exactly with aligned storage.")

    if kv_dtype == torch.bfloat16:
        assert torch.equal(ref, prefill((k, v), shifted(x), shifted(y)))
        print("Unaligned new BF16 KV also matches.")
        return

    k8, v8 = (torch.empty_like(x, dtype=k.dtype) for _ in range(2))
    backend._quantize_kv[((x.numel() + 2047) // 2048,)](
        x, y, k8, v8, x.numel(), 0.75, 1.25, 2048
    )
    for t, out, scale in [(x, k8, 0.75), (y, v8, 1.25)]:
        ref = (t.float() / scale).clamp(-448, 448).to(k.dtype)
        assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
    print("Verified E4M3 saturation and non-unit scaling.")


if __name__ == "__main__":
    check()
    check(torch.bfloat16)
