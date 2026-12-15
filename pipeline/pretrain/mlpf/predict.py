"""Readout of a [HitPF] checkpoint on the held-out events of a sample: the particle labels of every node, and the
per-object and per-cluster records of the HitPF evaluation (metrics.py).

Output, for OUT = the --out prefix:
  OUT_labels.npz   one int16 array per event, key "<source basename>:<event>": the particle of every node
                   (calorimeter hits first, then the tracks, the order of data.py), 0 = unassigned, 1..K
  OUT_records.npz  per view (model: all nodes; model_calo: calorimeter hits, targets with a deposit > 10 MeV;
                   pandora: the Pandora clusters on the same hits and targets):
                     <view>_obj_e, _obj_pdg, _obj_cls, _obj_found   one entry per truth object
                     <view>_clu_e, _clu_n, _clu_track, _clu_matched one entry per reconstructed cluster

The readout is model.assign with valid_argmax (only queries with objectness >= 0.5 compete for a node; mask
threshold 0.5, 0.1 for tracks), the mlpf M3D_VALID_ARGMAX readout. The held-out events are the first
--test-frac of the sorted source files, as in train.py.

  python predict.py --ckpt runs/pf/ep_009.pt --sources sources.txt --shard-cache work/cache --out out/zuds91
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load_shard, _shard_paths              # noqa: E402
from metrics import iou_match                           # noqa: E402
from model import load_checkpoint, collate, assign      # noqa: E402

KEYS = ["obj_e", "obj_pdg", "obj_cls", "obj_found", "clu_e", "clu_n", "clu_track", "clu_matched"]


def held_out(sources, test_frac):
    """The first test_frac of the sorted source files (at least one), the held-out set of train.py."""
    srcs = sorted(line.split()[0] for line in open(sources) if line.strip())
    return srcs[:max(1, math.ceil(test_frac * len(srcs)))]


def calo_view(ev):
    """The calorimeter hits of an event and the targets with a deposit above 10 MeV, the objects Pandora can see."""
    keep = ev["obj_dep"] > 0.01
    new = np.full(ev["K"] + 1, -1)
    new[:-1][keep] = np.arange(keep.sum())
    return dict(y=new[ev["y"][:ev["n_calo"]]], K=int(keep.sum()), obj_e=ev["obj_e"][keep],
                obj_pdg=ev["obj_pdg"][keep], obj_cls=ev["obj_cls"][keep], e=ev["e"][:ev["n_calo"]],
                ntype=ev["ntype"][:ev["n_calo"]])


def add_records(pred, ev, store):
    """Match the clusters pred (-1 = none) of one event to its objects and append the records to store."""
    pred = np.asarray(pred)
    pairs, cl, _ = iou_match(pred, ev["y"])
    found = np.zeros(ev["K"], bool)
    found[[o for _, o in pairs]] = True
    for k, v in (("obj_e", ev["obj_e"]), ("obj_pdg", ev["obj_pdg"]), ("obj_cls", ev["obj_cls"]), ("obj_found", found)):
        store[k].append(v)
    if len(cl):
        on = pred >= 0
        n = int(cl.max()) + 1
        store["clu_e"].append(np.bincount(pred[on], weights=ev["e"][on], minlength=n)[cl])
        store["clu_n"].append(np.bincount(pred[on], minlength=n)[cl])
        store["clu_track"].append(np.bincount(pred[on], weights=(ev["ntype"][on] == 1).astype(float), minlength=n)[cl] > 0)
        store["clu_matched"].append(np.isin(cl, [c for c, _ in pairs]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sources", required=True, help="source files of the sample, one per line (first column)")
    ap.add_argument("--shard-cache", required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--test-frac", type=float, default=0.1)
    ap.add_argument("--max-events", type=int, default=0)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_checkpoint(a.ckpt, dev)
    files = held_out(a.sources, a.test_frac)
    print(f"{a.ckpt} (epoch {ck['epoch']}), {len(files)} held-out files", flush=True)
    store = {v: {k: [] for k in KEYS} for v in ("model", "model_calo", "pandora")}
    labels, t0, n = {}, time.time(), 0
    with torch.no_grad():
        for src in files:
            for ev in load_shard(_shard_paths(src, a.shard_cache)[1]):
                b = collate([ev], dev)
                per_layer, _ = model(b)
                pred = assign(per_layer, b, valid_argmax=True)[0] - 1
                add_records(pred, ev, store["model"])
                cv = calo_view(ev)
                add_records(pred[:ev["n_calo"]], cv, store["model_calo"])
                add_records(ev["pandora"], cv, store["pandora"])
                labels[f"{ev['source']}:{ev['event']}"] = (pred + 1).astype(np.int16)
                n += 1
                if a.max_events and n >= a.max_events:
                    break
            if a.max_events and n >= a.max_events:
                break
    rec = {f"{v}_{k}": (np.concatenate(s[k]) if s[k] else np.array([])) for v, s in store.items() for k in KEYS}
    np.savez_compressed(out + "_records.npz", ckpt=a.ckpt, epoch=ck["epoch"], n_events=n, **rec)
    np.savez_compressed(out + "_labels.npz", **labels)
    print(f"{n} events in {time.time() - t0:.0f} s -> {out}_records.npz, {out}_labels.npz")
    for v in store:
        f, e = rec[f"{v}_obj_found"], rec[f"{v}_obj_e"]
        ce, cm = rec[f"{v}_clu_e"], rec[f"{v}_clu_matched"]
        ok, sel = e >= 0.1, ce >= 0.1
        print(f"  {v:11s} eff {f[ok].mean():.3f}  fake {(~cm[sel]).mean():.3f}  "
              f"fake-E {ce[sel][~cm[sel]].sum() / ce[sel].sum():.3f}")


if __name__ == "__main__":
    main()
