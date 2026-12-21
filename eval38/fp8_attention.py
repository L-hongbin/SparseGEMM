"""Run SGLang with dtype checks at the FlashInfer TRTLLM-GEN FMHA launch boundary."""

import functools
import runpy
import sys

import flashinfer.decode
import flashinfer.prefill
import torch


def verify_module(package, op, phase):
    original = package.get_trtllm_gen_fmha_module

    @functools.cache
    def checked_module():
        mod = original()
        launch = getattr(mod, op)
        seen = False

        class Checked:
            def __getattr__(self, name):
                return checked if name == op else getattr(mod, name)

        def checked(*args, **kwargs):
            nonlocal seen
            out, _, q, k, v = args[:5]
            tensors = (q, k, v)
            if any(
                t.dtype != torch.float8_e4m3fn or t.shape[-1] != 256 for t in tensors
            ):
                raise RuntimeError(
                    f"{phase} expected E4M3 HD256 QKV, got {[(t.dtype,t.shape) for t in tensors]}"
                )
            result = launch(*args, **kwargs)
            if not seen:
                print(
                    f"Q38_FP8 {phase} {op} QKV=E4M3 D=256 q={tuple(q.shape)} k={tuple(k.shape)} v={tuple(v.shape)} out={out.dtype}",
                    file=sys.stderr,
                    flush=True,
                )
                seen = True
            return result

        return Checked()

    package.get_trtllm_gen_fmha_module = checked_module


verify_module(flashinfer.prefill, "trtllm_paged_attention_context", "prefill")
verify_module(flashinfer.decode, "trtllm_paged_attention_decode", "decode")

if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
