"""Run the previous dense-attention baseline with only the MLP path changed."""

from xhigh import COUNTS, PORT, service as baseline

BASES = ("bf16", "fp8_attn8", "nvfp4_attn8")


def name(base):
    assert base in BASES
    return base.split("_")[0] + "_mlp_xhigh"


def service(gpu, base):
    assert base in BASES
    args, env = baseline(gpu, base)
    args[1 : args.index("--model-path")] = ["-m", "mlp_sparse.launch"]
    env.update(
        MLP_SPARSE_MIN_TOKENS="1",
        MLP_SPARSE_REQUIRE=base.split("_")[0],
        MLP_CHECK_DENSE_FP8_ATTN=str(int(base != "bf16")),
    )
    return args, env
