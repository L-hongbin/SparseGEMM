"""Build a private FA4 SM100 variant without changing installed code or caches."""

import functools
import importlib.util
import inspect
import sys
import tempfile
import types
import textwrap
from pathlib import Path

from flash_attn.cute import interface, flash_fwd_sm100
from flash_attn.cute import sm100_hd256_2cta_fmha_forward as hd


def _pack_single_query(source):
    """Keep pipeline barriers and TMEM stores converged. Only warp 0 owns
    live rows for one packed query with six Q heads per KV head."""
    begin = source.index("        tSrS_t2r, sp_meta = compress(tSrS_t2r)")
    end = source.index(
        "        # Notify mma warp that the 2nd half of P is ready", begin
    )
    init = source.index("        tSrP_r2t_f32 = cute.make_rmem_tensor(", begin)
    after = source.index("        tSrP_r2t = cute.make_tensor(", init)
    store = source.index("        for i in cutlass.range_constexpr(3):", after)
    body = source[begin:init] + source[after:store]
    body += "        softmax.update_row_sum(tSrS_t2r.load(), acc_scale, is_first)\n"
    body = body.replace("tSrS_t2r", "sp_scores").replace(
        "compress(sp_scores)", "compress(tSrS_t2r)"
    )
    alt = (
        source[init:after]
        + "        if warp_idx == 0:\n"
        + textwrap.indent(body, "    ")
    )
    alt += """        else:
            for j in cutlass.range_constexpr(cute.size(tSrP_r2t_f32)):
                tSrP_r2t_f32[j] = Float32(0.0)
            safe = cute.make_rmem_tensor(4, Int32)
            for j in cutlass.range_constexpr(4):
                safe[j] = Int32(0x44444444)
            write_meta(tSrP_r2t_f32, safe, self.q_dtype.width)
"""
    source = source[:begin] + alt + source[store:]
    original = "\n        softmax.update_row_sum(tSrS_t2r.load(), acc_scale, is_first)"
    if source.count(original) != 1 or "self.s0_s1_barrier = False" not in source:
        raise RuntimeError("Unsupported FA4 row sum or barrier configuration")
    return source.replace(original, "")


@functools.cache
def sparse_forward(
    hd256, fp8=False, sparse=True, native=True, *, decode_only=False, scheduled=False
):
    # The reference mask path uses the dedicated HD256 implementation.
    # The native path packs the probabilities in the generic SM100 kernel.
    native = native and sparse
    if hd256 and not fp8 and not native:
        source = inspect.getsource(hd)
        fragment = "tTMEM_LOADrS"
        cls = "BlackwellFusedMultiHeadAttentionForward"
        anchor = "        old_row_max = row_max\n        row_max = tTMEM_LOADrS.load().reduce"
    else:
        source = inspect.getsource(flash_fwd_sm100)
        fragment = "tSrS_t2r"
        cls = "FlashAttentionForwardSm100"
        anchor = "        row_max, acc_scale = softmax.update_row_max(tSrS_t2r.load(), is_first)"
    if source.count(anchor) != 1:
        raise RuntimeError("Unrecognized FA4 SM100 softmax layout")
    insertion = f"""        for group in cutlass.range_constexpr(cute.size({fragment}) // 4):
            prune_four({fragment}, 4 * group)
"""
    if native:

        def swap(old, new):
            nonlocal source
            if source.count(old) != 1:
                raise RuntimeError("FA4 sparse hook mismatch: " + old)
            source = source.replace(old, new)

        # Top-2 never removes the row maximum. Publish the rescaling
        # factor early so the correction warps can overlap compression.
        anchor = "        softmax.scale_subtract_rowmax(tSrS_t2r, row_max)"
        swap(anchor, "        tSrS_t2r, sp_meta = compress(tSrS_t2r)\n" + anchor)
        swap(
            "        # Sequence barrier arrive\n        if const_expr(self.s0_s1_barrier):",
            "        write_meta(tSrP_r2t_f32, sp_meta, self.q_dtype.width)\n        if const_expr(self.s0_s1_barrier):",
        )
        swap("self.split_P_arrive = n_block_size // 4 * 3", "self.split_P_arrive = 0")
        swap(
            "                sm100_utils.gemm_ptx_partial,",
            "                sparse_pv,",
        )
        swap(
            "for i in cutlass.range_constexpr(cute.size(tStP_r2t.shape[2])):",
            "for i in cutlass.range_constexpr(3):",
        )
        if decode_only:
            source = _pack_single_query(source)
            if scheduled:
                from .lookahead import specialize

                source = specialize(source, fp8)
    elif sparse:
        source = source.replace(anchor, insertion + anchor)
    if fp8:
        # With max_offset=8, allowing the new max to drift by 4 bits
        # would produce 4096 before P conversion (E4M3FN max is 448).
        # Always rescale on a larger tile maximum, for both A/B paths.
        threshold = "4.0 if const_expr(self.q_dtype.width == 8) else"
        if source.count(threshold) != 1:
            raise RuntimeError("Unrecognized FP8 rescaling policy")
        source = source.replace(
            threshold, "0.0 if const_expr(self.q_dtype.width == 8) else"
        )
    # CuTe's JIT reads source files when compiling a new shape.
    work = tempfile.TemporaryDirectory(prefix="fa4_sparse_")
    path = Path(work.name, "kernel.py")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(
        f"_fa4_{cls}_{hd256}_{fp8}_{sparse}_{native}"
        + ("_True" if decode_only else "")
        + ("_Scheduled" if scheduled else ""),
        path,
    )
    module = importlib.util.module_from_spec(spec)
    module._work = work
    from .online import prune_four

    from .native import compress, write_meta, sparse_pv

    module.compress = compress
    module.write_meta = write_meta
    module.sparse_pv = sparse_pv
    module.prune_four = prune_four
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # Separate global lookup and compile cache, even if dense FA4 was called first.
    base = interface._flash_attn_fwd
    env = dict(base.__globals__)
    env["DescaleTensors"] = module.DescaleTensors
    kernel = getattr(module, cls)
    if hd256 and (fp8 or native):
        # Generic SM100 FP8 supports descales. Two S slots plus one O
        # slot use all 512 TMEM columns when the value dimension is 256.
        def build(*args, **kwargs):
            if not fp8:
                kwargs.update(is_persistent=False, use_clc_scheduler=False)
            kwargs.update(q_stage=1, use_2cta_instrs=False)
            obj = kernel(*args, **kwargs)
            if not fp8:
                obj.overlap_sO_sQ = True
                obj.num_regs_softmax, obj.num_regs_correction, obj.num_regs_other = (
                    192,
                    80,
                    48,
                )
            return obj

        env["BlackwellFusedMultiHeadAttentionForward"] = build
    else:
        env[cls] = kernel
    fwd = types.FunctionType(
        base.__code__, env, base.__name__, base.__defaults__, base.__closure__
    )
    fwd.__kwdefaults__ = base.__kwdefaults__
    env[base.__name__] = fwd
    fwd.compile_cache = {}
    return fwd
