"""Extra robustness experiments for the paper.

  * spatial-block hold-out (K folds): SLM-Net is retrained WITHOUT any tile from the held-out 30x60 degree blocks (nor within 5 degrees of
    a held-out test tile), then evaluated on those held-out test tiles against the classical methods. Answers "does it only work
    near the places it was trained on?".
  * data scaling: SLM-Net retrained on 25% / 50% of the training tiles.

    python -m slmnet.run_extra folds                         # write results/block_folds.json
    python -m slmnet.run_extra train --kind block --fold 0
    python -m slmnet.run_extra train --kind scaling --frac 0.25
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, torch
from . import train

LAT_B, LON_B, BUFFER, K = 30.0, 60.0, 5.0, 3


def bid(lat, lon):
    return int(np.floor((lat + 90) / LAT_B)) * 100 + int(np.floor((lon + 180) / LON_B))


def block_assignment(test_meta, k=K):
    """Blocks that contain test tiles are dealt round-robin to folds (sorted by block id -> deterministic)."""
    blocks = sorted({bid(m["lat"], m["lon"]) for m in test_meta})
    return {b: i % k for i, b in enumerate(blocks)}


def fold_info(test_meta, fold, k=K):
    asg = block_assignment(test_meta, k)
    held = [i for i, m in enumerate(test_meta) if asg[bid(m["lat"], m["lon"])] == fold]
    held_blocks = {b for b, f in asg.items() if f == fold}
    return held, held_blocks


def keep_tiles(meta, test_meta, held, held_blocks):
    """Indices of training/validation tiles that stay: outside the held-out blocks and >= BUFFER degrees from every held-out test tile."""
    hl = np.array([[test_meta[i]["lat"], test_meta[i]["lon"]] for i in held])
    keep = []
    for j, m in enumerate(meta):
        if bid(m["lat"], m["lon"]) in held_blocks:
            continue
        if (np.maximum(np.abs(hl[:, 0] - m["lat"]), np.abs(hl[:, 1] - m["lon"])) < BUFFER).any():
            continue
        keep.append(j)
    return keep


def _subset(sp, idx):
    ix = torch.tensor(idx, device=sp["tiles"].device, dtype=torch.long)
    return dict(tiles=sp["tiles"][ix], meta=[sp["meta"][i] for i in idx], lat=sp["lat"][ix])


def write_folds(path="results/block_folds.json"):
    data = train.load_split("cpu")
    tm = data["test"]["meta"]
    out = {}
    for f in range(K):
        held, hb = fold_info(tm, f)
        kt = keep_tiles(data["train"]["meta"], tm, held, hb); kv = keep_tiles(data["val"]["meta"], tm, held, hb)
        out[str(f)] = dict(test_tiles=held, regions=sorted({tm[i]["region"] for i in held}), n_train=len(kt), n_val=len(kv),
                           n_train_full=len(data["train"]["meta"]), blocks=sorted(held_blocks_to_list(hb)))
        print(f"fold {f}: {len(held)} held-out test tiles in {len(out[str(f)]['regions'])} regions; train {len(kt)}/{len(data['train']['meta'])}, val {len(kv)}/{len(data['val']['meta'])}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)
    return out


def held_blocks_to_list(hb):
    return [int(b) for b in hb]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["folds", "train"])
    ap.add_argument("--kind", choices=["block", "scaling"]); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--name", default="slm_net"); ap.add_argument("--init", default=None); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if a.cmd == "folds":
        write_folds(); return
    torch.set_num_threads(2)
    orig = train.load_split

    def patched(device, *args, **kw):
        d = orig(device, *args, **kw)
        if a.kind == "block":
            tm = d["test"]["meta"]; held, hb = fold_info(tm, a.fold)
            d["train"] = _subset(d["train"], keep_tiles(d["train"]["meta"], tm, held, hb))
            d["val"] = _subset(d["val"], keep_tiles(d["val"]["meta"], tm, held, hb))
        else:
            n = len(d["train"]["meta"]); rng = np.random.RandomState(123)
            d["train"] = _subset(d["train"], sorted(rng.choice(n, int(round(a.frac * n)), replace=False).tolist()))
        print(f"[extra] {a.kind}: train tiles {len(d['train']['meta'])}, val tiles {len(d['val']['meta'])}", flush=True)
        return d

    train.load_split = patched
    out = f"runs/block/f{a.fold}" if a.kind == "block" else f"runs/scaling/f{int(round(a.frac * 100))}{a.tag}"
    train.train(a.name, 0, a.steps, out, a.lr, 32, "real", a.init)


if __name__ == "__main__":
    main()
