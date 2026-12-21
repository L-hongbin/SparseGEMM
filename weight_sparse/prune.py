"""Sequential 2:4 SparseGPT for the BF16 Qwen3.8-27B language MLP."""

import hashlib, json, math, os, random, struct, time
from pathlib import Path
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from safetensors import safe_open
from transformers.models.qwen3_5 import modeling_qwen3_5 as m
from paths import SOURCE, STAGE, DEST

INDEX = json.loads((SOURCE / "model.safetensors.index.json").read_text())["weight_map"]
BLOCK, DAMP, SAMPLES, LENGTH, SEED = 128, 0.01, 128, 2048, 38
PREFIX = "model.language_model."
BF = torch.bfloat16


def tokens(split):
    path = Path(f"/tmp/q38/wikitext-{split}.parquet")
    lines = pq.read_table(path, columns=["text"])["text"].to_pylist()
    tokenizer = Tokenizer.from_file(str(SOURCE / "tokenizer.json"))
    ids = tokenizer.encode("\n\n".join(lines), add_special_tokens=False).ids
    return ids, hashlib.sha256(path.read_bytes()).hexdigest()


def get(k, root=SOURCE):
    with safe_open(root / INDEX[k], framework="pt", device="cpu") as f:
        return f.get_tensor(k).cuda()


def load_layer(cfg, i):
    prefix = PREFIX + f"layers.{i}."
    layer = m.Qwen3_5DecoderLayer(cfg, i)
    sd = {k[len(prefix) :]: get(k) for k in INDEX if k.startswith(prefix)}
    layer.load_state_dict(sd, strict=True, assign=True)
    return layer.eval().cuda()


def store(k, w):
    assert (STAGE / ".copied").exists() and not DEST.exists()
    path = STAGE / INDEX[k]
    assert not path.samefile(SOURCE / INDEX[k])
    with path.open("r+b") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(size))[k]
        a, b = entry["data_offsets"]
        assert entry["shape"] == list(w.shape) and entry["dtype"] == "BF16"
        assert b - a == w.numel() * 2 and w.dtype == BF
        f.seek(8 + size + a)
        assert f.write(w.contiguous().view(torch.uint8).cpu().numpy()) == b - a


def inverse_factor(x):
    # H=U U^T by reversing the order before Cholesky, so U^-1 is the
    # upper Cholesky factor of inv(H). Avoid an explicit inverse of H.
    x = x.flatten(0, -2)
    h = torch.zeros((x.shape[1],) * 2, device=x.device)
    for chunk in x.split(8192):
        a = chunk.float()
        h.addmm_(a.T, a, alpha=1 / len(x))
    h.diagonal().add_(DAMP * h.diagonal().mean())
    u = torch.linalg.cholesky(h.flip((0, 1))).flip((0, 1))
    return torch.linalg.solve_triangular(
        u, torch.eye(len(u), device=x.device), upper=True
    )


class Solver:
    """Capture per-column updates once per shape, then replay for each block."""

    def __init__(self, n, pair=False):
        self.group = 8 if pair else 4
        self.work = torch.zeros(n, BLOCK, device="cuda")
        self.u = torch.eye(BLOCK, device="cuda")
        self.err = torch.empty_like(self.work)
        self.out = torch.empty_like(self.work)
        self.step()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.step()

    def step(self):
        for j in range(0, BLOCK, self.group):
            score = (
                self.work[:, j : j + self.group] / self.u.diagonal()[j : j + self.group]
            ).abs()
            if self.group == 8:
                score = score.view(-1, 4, 2).square().sum(2)
            keep = torch.zeros_like(score, dtype=torch.bool)
            keep.scatter_(1, score.topk(2, dim=1, sorted=False).indices, True)
            if self.group == 8:
                keep = keep.repeat_interleave(2, dim=1)
            for t in range(self.group):
                col = j + t
                q = self.work[:, col] * keep[:, t]
                self.out[:, col].copy_(q)
                e = (self.work[:, col] - q) / self.u[col, col]
                self.err[:, col].copy_(e)
                self.work[:, col:].addcmul_(
                    e[:, None], self.u[col, col:][None, :], value=-1.0
                )

    def prune(self, w, u):
        w = w.float().contiguous()
        for j in range(0, w.size(1), BLOCK):
            end = j + BLOCK
            self.work.copy_(w[:, j:end])
            self.u.copy_(u[j:end, j:end])
            self.graph.replay()
            w[:, j:end].copy_(self.out)
            if end < w.size(1):
                w[:, end:].addmm_(self.err, u[j:end, end:], alpha=-1.0)
        w = w.to(BF)
        assert (
            torch.isfinite(w).all()
            and (w.view(-1, 4, self.group // 4).ne(0).any(2).sum(1) <= 2).all()
        )
        return w


def config():
    cfg = m.Qwen3_5TextConfig.from_pretrained(SOURCE)
    cfg._attn_implementation = "sdpa"
    return cfg


def embed_positions(cfg, x):
    ids = torch.arange(x.size(1), device=x.device).expand(x.size(0), -1)
    rot = m.Qwen3_5TextRotaryEmbedding(config=cfg).cuda()
    return dict(
        position_ids=ids, position_embeddings=rot(x, ids[None].expand(3, -1, -1))
    )


@torch.no_grad()
def main(sink=None):
    assert m.is_fast_path_available and (sink is not None or not DEST.exists())
    pair = sink is not None
    cfg = config()
    ids, sha = tokens("train")
    rng = random.Random(SEED)
    starts = [rng.randrange(len(ids) - LENGTH) for _ in range(SAMPLES)]
    x = F.embedding(
        torch.tensor([ids[i : i + LENGTH] for i in starts], device="cuda"),
        get(PREFIX + "embed_tokens.weight"),
    )
    args = embed_positions(cfg, x[:8])
    print("calibration", x.shape, x.dtype, sha, flush=True)
    down_only = os.getenv("Q38_DOWN_ONLY") == "1"
    gu_solver = None if down_only else Solver(34816, pair)
    down_solver = Solver(5120, pair)
    report = dict(
        method="SparseGPT",
        pattern="paired 4:8" if pair else "2:4",
        projections="down_only" if down_only else "gate_up_and_down",
        axis="K",
        block=BLOCK,
        damping=DAMP,
        calibration="Salesforce/wikitext wikitext-2-raw-v1 train",
        sha256=sha,
        seed=SEED,
        starts=starts,
        seq_len=LENGTH,
        layers=[],
    )
    for i in range(64):
        start = time.time()
        layer = load_layer(cfg, i)
        # Explicitly split the decoder layer at its MLP input.
        residual = []
        for b in x.split(8):
            h = layer.input_layernorm(b)
            if layer.layer_type == "linear_attention":
                out = layer.linear_attn(
                    hidden_states=h, cache_params=None, attention_mask=None
                )
            else:
                out, _ = layer.self_attn(
                    hidden_states=h, attention_mask=None, past_key_values=None, **args
                )
            residual.append(b + out)
        x = torch.cat(residual)
        del residual
        mlp = layer.mlp
        before = torch.cat([layer.post_attention_layernorm(b) for b in x.split(8)])
        w = torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])
        gu = w if down_only else gu_solver.prune(w, inverse_factor(before))
        gate, up = gu.chunk(2)
        del w
        mid = torch.cat(
            [F.silu(F.linear(b, gate)) * F.linear(b, up) for b in before.split(8)]
        )
        down = down_solver.prune(mlp.down_proj.weight, inverse_factor(mid))
        del before
        for b, a in zip(x.split(8), mid.split(8)):
            b.add_(F.linear(a, down))
        del mid
        assert torch.isfinite(x).all()
        if sink is not None:
            rec = sink.save_layer(i, gu, down)
            report["layers"].append(rec)
            print(time.ctime(), rec, round(time.time() - start, 2), "s", flush=True)
            del layer, gu, gate, up, down
            continue
        while not (STAGE / ".copied").exists():
            time.sleep(2)
        rec = {"layer": i}
        for proj, w in zip(("gate", "up", "down"), (gate, up, down)):
            key = PREFIX + f"layers.{i}.mlp.{proj}_proj.weight"
            store(key, w)
            assert torch.equal(get(key, STAGE), w)
            rec[proj] = w.count_nonzero().item()
        del layer, gu, gate, up, down
        report["layers"].append(rec)
        print(time.ctime(), rec, round(time.time() - start, 2), "s", flush=True)
    if sink is not None:
        return sink.finish(report)
    (STAGE / "sparse_mlp.json").write_text(json.dumps(report, indent=2))
    (STAGE / ".copied").unlink()
    STAGE.rename(DEST)
    print("saved", DEST, flush=True)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
