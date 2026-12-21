"""Build independent FP8 and NVFP4 checkpoints, keeping the original non-MLP tensors."""

import json, struct, sys, time, os
import torch
from safetensors import safe_open
from paths import quant_paths, DEST
from prune import PREFIX, main, get

F8 = torch.float8_e4m3fn


def e2m1(x):
    # Midpoints of positive E2M1 codewords, ties to nearest even.
    boundaries = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    code = torch.bucketize(x.abs(), boundaries)
    code = code + (
        (code % 2 == 1) & (x.abs() == boundaries[code.clamp_max(6)]) & (code < 7)
    )
    return code.to(torch.uint8) | ((x < 0).to(torch.uint8) << 3)


def quant_fp4(w, global_scale):
    x = w.float().view(*w.shape[:-1], -1, 32)
    scale = (x.abs().amax(2) / (6 * global_scale)).clamp(2**-9, 448).to(F8)
    val = e2m1(x / (global_scale * scale.float().unsqueeze(2))).flatten(1)
    data = val[:, ::2] | (val[:, 1::2] << 4)
    return data.contiguous(), scale.view(torch.uint8).repeat_interleave(2, dim=1).view(
        F8
    )


def quant_fp8(w):
    n, k = w.shape
    x = w.float().view(n // 128, 128, k // 128, 128)
    scale = (x.abs().amax((1, 3)).clamp_min(1.0e-10) / 448).log2().ceil().exp2()
    return (x / scale[:, None, :, None]).view(n, k).to(F8), scale.bfloat16()


class Sink:
    def __init__(self, kind):
        self.kind = kind
        self.src, self.stage, self.dest = quant_paths(kind)
        assert not self.dest.exists() and (self.stage / ".copied").exists()
        self.index = json.loads(
            (self.stage / "model.safetensors.index.json").read_text()
        )["weight_map"]

    def store(self, k, w):
        p = self.stage / self.index[k]
        assert not p.samefile(self.src / self.index[k])
        with p.open("r+b") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            entry = json.loads(f.read(size))[k]
            a, b = entry["data_offsets"]
            assert entry["shape"] == list(w.shape) and b - a == w.nbytes, (
                k,
                w.shape,
                entry,
            )
            f.seek(8 + size + a)
            assert (
                f.write(w.reshape(-1).contiguous().view(torch.uint8).cpu().numpy())
                == b - a
            )
        with safe_open(p, framework="pt") as f:
            actual = f.get_tensor(k).cuda()
            assert actual.dtype == w.dtype and torch.equal(
                actual.reshape(-1).view(torch.uint8), w.reshape(-1).view(torch.uint8)
            )

    def save_layer(self, i, gu, down):
        rec = {"layer": i}
        down_only = os.getenv("Q38_DOWN_ONLY") == "1"
        for w, names in [(gu, ["gate", "up"]), (down, ["down"])]:
            if self.kind == "nvfp4":
                glob = w.abs().amax().float() / (6.0 * 448.0)
            for proj, part in zip(names, w.chunk(len(names))):
                key = PREFIX + f"layers.{i}.mlp.{proj}_proj."
                if self.kind == "nvfp4":
                    data, scale = quant_fp4(part, glob)
                    self.store(key + "weight_scale", scale)
                    self.store(key + "weight_scale_2", glob)
                    pairs = (data & 119).ne(0)
                    if not (down_only and names == ["gate", "up"]):
                        assert pairs.view(-1, 4).sum(1).max() <= 2
                    rec[proj] = pairs.sum().item()
                else:
                    data, scale = quant_fp8(part)
                    self.store(key + "weight_scale_inv", scale)
                    nonzero = (data.view(torch.uint8) & 127).ne(0)
                    if not (down_only and names == ["gate", "up"]):
                        assert nonzero.view(-1, 4).sum(1).max() <= 2
                    rec[proj] = nonzero.sum().item()
                self.store(key + "weight", data)
        return rec

    def finish(self, report):
        report.update(
            precision=self.kind,
            base_checkpoint=str(self.src),
            count_unit="nonzero pairs" if self.kind == "nvfp4" else "nonzeros",
        )
        assert len(report["layers"]) == 64
        (self.stage / "sparse_mlp.json").write_text(json.dumps(report, indent=2))
        (self.stage / ".copied").unlink()
        self.stage.rename(self.dest)
        print(time.ctime(), "saved", self.dest, flush=True)


@torch.no_grad()
def convert(kind):
    sink = Sink(kind)
    if kind == "nvfp4":
        main(sink)
        return
    report = json.loads((DEST / "sparse_mlp.json").read_text())
    report.update(layers=[], pruned_source=str(DEST))
    for i in range(64):
        gate, up, down = [
            get(PREFIX + f"layers.{i}.mlp.{p}_proj.weight", DEST)
            for p in ("gate", "up", "down")
        ]
        rec = sink.save_layer(i, torch.cat([gate, up]), down)
        print(time.ctime(), rec, flush=True)
        report["layers"].append(rec)
    sink.finish(report)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        convert(sys.argv[1])
