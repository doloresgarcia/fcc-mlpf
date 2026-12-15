"""Inputs of the energy correction (energy_correction.py) and the references of the event metric (event_energy.py),
one npz per source file, for the held-out events of a labels npz (predict.py, optionally after bad_tracks.py).

Per source file OUTDIR/<stem>.npz, events concatenated:
  node level  h10      x, y, z [mm], node-type one-hot (5), E, p: the mlpf ndata["h"] layout and units
              chi2     chi2/ndf of the tracks, 0 for hits                 (mlpf ndata["chi_squared_tracks"])
              pred     int16 particle labels (0 = none, 1..K)
              true     int32 truth objects + 1 (0 = noise), for the true-clustering reference
  track level tp       AtIP momentum vector of the calorimeter-reaching tracks (mlpf ndata["pos_pxpypz_at_vertex"])
  event level node_off, trk_off, n_calo, event
              p4_nocalo  summed pion 4-vector of the fitted tracks without a calorimeter state (not model inputs;
                         added to every reconstruction by event_energy.py)
              gen_E, gen_m          visible energy and mass of the generator (status 1, no neutrinos)
              pandora_E, pandora_m  energy and mass of the PandoraPFOs

  python export_clusters.py --labels out/zuds91_ep_labels.npz --sources sources.txt --shard-cache work/cache \
      --chain-work work/chain --model v2 --outdir out/zuds91_clusters        [or --tracks-dir DIR]
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load_shard, _shard_paths, track_momentum, chain_paths, detectors   # noqa: E402

M_PI = 0.13957
NEUTRINOS = [12, 14, 16]


def p4(px, py, pz, m):
    return np.stack([np.sqrt(px ** 2 + py ** 2 + pz ** 2 + m ** 2), px, py, pz], -1)


def visible(p):
    """Energy and invariant mass of a set of 4-vectors [n, 4]."""
    s = p.sum(0) if len(p) else np.zeros(4)
    return s[0], np.sqrt(max(s[0] ** 2 - s[1:] @ s[1:], 0.0))


def tracks_path(src, a):
    stem = os.path.basename(src).replace(".edm4hep.root", "")
    if a.tracks_dir:
        return os.path.join(a.tracks_dir, f"{stem}.tracks.parquet")
    return chain_paths(src, a.chain_work, a.model)[2]


def one_file(job):
    src, labels, a = job
    stem = os.path.basename(src)
    out = os.path.join(a.outdir, stem.replace(".edm4hep.root", ".npz"))
    if os.path.exists(out):
        return out
    b_tesla = detectors.get(a.detector)["b_tesla"]
    trk = pq.read_table(tracks_path(src, a)).to_pandas()
    f = uproot.open(src)["events"]
    mc = f.arrays([f"MCParticles.{c}" for c in ("PDG", "generatorStatus", "mass", "momentum.x", "momentum.y",
                                                "momentum.z")], library="np")
    pf = f.arrays([f"PandoraPFOs.{c}" for c in ("energy", "momentum.x", "momentum.y", "momentum.z")], library="np")
    H, C, P, Y, TP, EV, NC, NN, NT, P4, REF = [], [], [], [], [], [], [], [], [], [], []
    for ev in load_shard(_shard_paths(src, a.shard_cache)[1]):
        i = ev["event"]
        key = f"{stem}:{i}"
        if key not in labels:
            continue
        t = trk[trk.event == i]
        p = track_momentum(t.omega.values, t.tanl.values, b_tesla)
        pt = p / np.sqrt(1 + t.tanl.values ** 2)
        pvec = np.stack([pt * np.cos(t.phi.values), pt * np.sin(t.phi.values), pt * t.tanl.values], -1)
        has_calo = np.isfinite(t.calo_x.values)
        if has_calo.sum() != ev["n_track"]:
            raise ValueError(f"{key}: {has_calo.sum()} calorimeter-reaching tracks in the table, {ev['n_track']} in the shard")
        x = np.asarray(ev["x"], np.float32)
        h10 = x[:, :10].copy()
        h10[:, :3] *= 1000.0                                   # m -> mm, the mlpf units
        lab = labels[key]
        st, pdg = mc["MCParticles.generatorStatus"][i], np.abs(mc["MCParticles.PDG"][i])
        sel = (st == 1) & ~np.isin(pdg, NEUTRINOS)
        gen = p4(*(mc[f"MCParticles.momentum.{c}"][i][sel] for c in "xyz"), mc["MCParticles.mass"][i][sel])
        pan = np.stack([pf["PandoraPFOs.energy"][i]] + [pf[f"PandoraPFOs.momentum.{c}"][i] for c in "xyz"], -1)
        REF.append([*visible(gen), *visible(pan)])
        H.append(h10); C.append(x[:, 10]); P.append(lab.astype(np.int16))
        Y.append((np.asarray(ev["y"]) + 1).astype(np.int32)); TP.append(pvec[has_calo])
        EV.append(i); NC.append(ev["n_calo"]); NN.append(len(x)); NT.append(int(has_calo.sum()))
        nocalo = p4(*pvec[~has_calo].T, M_PI)
        P4.append(nocalo.sum(0) if len(nocalo) else np.zeros(4))
    REF = np.array(REF).reshape(-1, 4)
    d = dict(h10=np.concatenate(H), chi2=np.concatenate(C), pred=np.concatenate(P), true=np.concatenate(Y),
             tp=np.concatenate(TP) if TP else np.zeros((0, 3)),
             node_off=np.concatenate([[0], np.cumsum(NN)]), trk_off=np.concatenate([[0], np.cumsum(NT)]),
             n_calo=np.array(NC), event=np.array(EV), p4_nocalo=np.array(P4).reshape(-1, 4), source=np.array(stem),
             gen_E=REF[:, 0], gen_m=REF[:, 1], pandora_E=REF[:, 2], pandora_m=REF[:, 3])
    np.savez(out + ".tmp.npz", **d)
    os.replace(out + ".tmp.npz", out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--shard-cache", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--chain-work", help="run_chain.sh work directory (track tables in tracks_<model>/)")
    ap.add_argument("--model", help="[T] model name of the chain")
    ap.add_argument("--tracks-dir", help="flat directory of <stem>.tracks.parquet (instead of --chain-work)")
    ap.add_argument("--detector", default="cld")
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if not a.tracks_dir and not (a.chain_work and a.model):
        ap.error("give --tracks-dir or --chain-work and --model")
    a.outdir = os.path.abspath(a.outdir)
    os.makedirs(a.outdir, exist_ok=True)
    lab = np.load(a.labels)
    labels = {k: lab[k] for k in lab.files}
    stems = {k.split(":")[0] for k in labels}
    srcs = [s for s in (line.split()[0] for line in open(a.sources) if line.strip()) if os.path.basename(s) in stems]
    jobs = [(s, {k: v for k, v in labels.items() if k.startswith(os.path.basename(s) + ":")}, a) for s in srcs]
    with Pool(a.jobs) as pool:
        for n, o in enumerate(pool.imap_unordered(one_file, jobs), 1):
            if n % 20 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} {o}", flush=True)


if __name__ == "__main__":
    main()
