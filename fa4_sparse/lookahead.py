"""Source hooks for the private SM100 single-query sparse decode specialization."""

import textwrap


def specialize(source, fp8):
    def swap(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError("Unexpected FA4 decode layout: " + old)
        source = source.replace(old, new)

    # q_stage=1 frees a warp group's registers. The four groups now use
    # 248 + 64 + 104 + 64 registers per thread in aggregate, below 512.
    swap(
        "        self._setup_attributes()",
        """        self.num_regs_softmax, self.num_regs_correction, self.num_regs_other = 248, 104, 64
        self._setup_attributes()""",
    )
    swap(
        "should_rescale = cute.arch.vote_ballot_sync(scale < 1.0) != 0",
        "should_rescale = cute.arch.vote_ballot_sync((scale < 1.0) & (tidx < 6)) != 0",
    )

    if not fp8:
        # BF16 uses nonpersistent CTAs and just two KV stages. Its MMA loop
        # needs to free V before waiting for the next K for best throughput.
        a = source.index(
            "        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())",
            source.index("    def kernel("),
        )
        b = source.index("        return\n\n    @cute.jit\n    def load(", a)
        return (
            source[:a]
            + """        assert const_expr(self.tile_scheduler_cls == SingleTileScheduler)
        if mSeqUsedK[cute.arch.block_idx()[2]] > 0:
"""
            + textwrap.indent(source[a:b], "    ")
            + source[b:]
        )

    # One 128-row tile per KV head, four heads per segment. Keep the
    # persistent grid fixed on replay, vary its logical work count on device.
    swap(
        "        if is_varlen_q:\n            self.TileScheduler",
        """        self.is_persistent = True
        self.use_clc_scheduler = False
        self.scheduling_mode = SchedulingMode.STATIC
        if is_varlen_q:
            self.TileScheduler""",
    )
    swap(
        "            tile_scheduler = self.tile_scheduler_cls.create(tile_sched_params)",
        """            assert const_expr(self.tile_scheduler_cls == StaticPersistentTileScheduler)
            tile_sched_params.total_blocks_cluster = mPageTable[0, mPageTable.shape[1] - 1] * 4
            tile_scheduler = self.tile_scheduler_cls.create(tile_sched_params)""",
    )

    # TMEM columns 0:128 and 128:256 alternate as score/packed-P storage.
    # Issue QK(i+1) while softmax compresses tile i. Keep the commit *after*
    # PV(i) so correction cannot rescale O before that MMA completes.
    a = source.index("                        # 2. acquire corrected O0/O1_partial")
    b = source.index("                        # GEMM_QK0i (Q0 * Ki -> S0)", a)
    c = source.index("                        # 3. release S0 / S1", b)
    source = source[:a] + source[b:c] + source[a:b] + source[c:]
    swap(
        "sm100_utils.gemm_ptx_precomputed_varname,\n                self.tmem_s_offset[stage],",
        "sm100_utils.gemm_ptx_precomputed_varname,",
    )
    swap(
        "                tOrP[None, None, None, stage],\n                sA=None,",
        "                sA=None,",
    )
    # The existing tOrP stage stride accounts for E4M3 vs FP32 element sizes.
    # The producer and consumer phases advance across persistent work tiles.
    for indent, address in (
        (20, "P_full_O_rescaled_phase"),
        (24, "(P_full_O_rescaled_phase ^ 1)"),
    ):
        pad = " " * (indent + 4)
        qk = "gemm_Si[stage](\n" + pad
        pv = "gemm_Pi[stage](\n" + pad
        swap(
            qk + "smem_desc_start_b=",
            qk + address + " * 128,\n" + pad + "smem_desc_start_b=",
        )
        swap(
            pv + "tCrB=tOrVi,",
            pv
            + "tOrP[None, None, None, P_full_O_rescaled_phase],\n"
            + pad
            + "tCrB=tOrVi,",
        )
    load = "        cute.copy(thr_tmem_load, tStS_t2r, tSrS_t2r)"
    swap(
        load,
        """        tStS_t2r = cute.make_tensor(tStS_t2r.iterator + mma_si_consumer_phase * 128, tStS_t2r.layout)
        tStP_r2t = cute.make_tensor(tStP_r2t.iterator + mma_si_consumer_phase * 128, tStP_r2t.layout)
"""
        + load,
    )
    return source
