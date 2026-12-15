"""Track-cluster consistency (E/p) check on [HitPF] particle labels, the mlpf remove_bad_tracks_from_cluster rule.

A track whose cluster's calorimeter energy disagrees with its momentum,
    |E_calo - p| / p > 2 / sqrt(p)   (E_calo: sum of the cluster's calorimeter-hit energies, p [GeV]),
and whose cluster has no muon-system hit, is taken out of the cluster (label 0). The cluster then becomes a
neutral particle with its calorimeter energy, and the momentum of the track is not counted.

Why: the model sometimes attaches a track to a small calorimeter fragment while the shower of that particle
forms a separate cluster without a track; counting the track momentum and the neutral shower counts the energy
twice. The effect grows with the jet energy (on Z->uds 2T, about 0.2 such tracks per event at 91 GeV and 1.2 at
365 GeV), and without the check the event-energy resolution of the model degrades at high sqrt(s).

  python bad_tracks.py --labels out/zuds91_labels.npz --out out/zuds91_ep_labels.npz \
      --sources sources.txt --shard-cache work/cache
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load_shard, _shard_paths   # noqa: E402

TYPE_MUON = 4
E_COL, P_COL = 8, 9                          # node features of data.py: x y z, one-hot(5), E, p, chi2/ndf


def remove_bad_tracks(lab, ev):
    """lab: labels of one event (0 = none, 1..K), calorimeter hits first. Returns (new labels, n removed, n tracks)."""
    lab = lab.astype(np.int64).copy()
    nc, x, nt = ev["n_calo"], ev["x"], ev["ntype"]
    removed = n_tracks = 0
    for c in np.unique(lab[nc:][lab[nc:] > 0]):
        in_c = lab == c
        trk = np.nonzero(in_c[nc:])[0] + nc
        e_calo = x[:nc, E_COL][in_c[:nc]].sum()
        p = x[trk, P_COL]
        n_muon = np.sum(in_c[:nc] & (nt[:nc] == TYPE_MUON))
        bad = (np.abs(e_calo - p) / p > 2.0 / np.sqrt(p)) & (n_muon == 0)
        lab[trk[bad]] = 0
        removed += int(bad.sum())
        n_tracks += len(trk)
    return lab, removed, n_tracks


def one_file(args):
    src, labels, cache = args
    stem = os.path.basename(src)
    out, removed, n_tracks = {}, 0, 0
    for ev in load_shard(_shard_paths(src, cache)[1]):
        key = f"{stem}:{ev['event']}"
        if key in labels:
            lab, r, t = remove_bad_tracks(labels[key], ev)
            out[key] = lab.astype(np.int16)
            removed += r
            n_tracks += t
    return out, removed, n_tracks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="labels npz of predict.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--shard-cache", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    lab = np.load(a.labels)
    labels = {k: lab[k] for k in lab.files}
    stems = {k.split(":")[0] for k in labels}
    srcs = [s for s in (line.split()[0] for line in open(a.sources) if line.strip()) if os.path.basename(s) in stems]
    jobs = [(s, {k: v for k, v in labels.items() if k.startswith(os.path.basename(s) + ":")}, a.shard_cache) for s in srcs]
    with Pool(a.jobs) as pool:
        res = pool.map(one_file, jobs)
    merged = {}
    for r in res:
        merged.update(r[0])
    removed, n_tracks = sum(r[1] for r in res), sum(r[2] for r in res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **merged)
    print(f"{len(merged)} events; removed {removed} of {n_tracks} clustered tracks ({removed / max(n_tracks, 1):.1%})"
          f" -> {a.out}")


if __name__ == "__main__":
    main()
