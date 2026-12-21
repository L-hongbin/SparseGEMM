from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "model/Qwen3.8-27B"
DEST = SOURCE.with_name(SOURCE.name + "-BF16-MLP-SparseGPT-2of4")
STAGE = DEST.with_name(DEST.name + ".building")
if os.getenv("Q38_DOWN_ONLY") == "1":
    DEST = SOURCE.with_name(SOURCE.name + "-BF16-MLP-Down-SparseGPT-2of4")
    STAGE = DEST.with_name(DEST.name + ".building")


def quant_paths(kind):
    assert kind in ("fp8", "nvfp4")
    source = SOURCE.with_name(SOURCE.name + "-" + kind.upper())
    dest = source.with_name(
        source.name
        + "-MLP-"
        + ("Down-SparseGPT-" if os.getenv("Q38_DOWN_ONLY") == "1" else "SparseGPT-")
        + ("2of4" if kind == "fp8" else "pair4of8")
    )
    return source, dest.with_name(dest.name + ".building"), dest
