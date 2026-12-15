"""Energy and particle type of [HitPF] clusters with the mlpf energy-correction and PID heads (GATr), as in the mlpf
evaluation (--correction --ec-model gatr-neutrals --regress-pos --regress-unit-p --add-track-chis --PID-4-class
--separate-PID-GATr --n-layers-PID-head 3 --restrict_PID_charge).

The heads are mlpf code: set MLPF_REPO to an mlpf checkout and run in its environment (dgl, gatr; e.g. the
dologarcia/gatr:v9 container). Checkpoints with the same heads (492 tensors) work as they are: the mlpf
040226_basic_ecor (trained on CLD_o2_v05, before Birks' law in the HCal scintillator) or a retrained one for
CLD_o2_v08 (e.g. B. Dudar's gun_in_cone 2T training, converted to the mlpf key names).

Reads the npz of export_clusters.py. For each labelling scheme (pred = model labels, true = truth objects) and each
cluster it builds the mlpf per-cluster graph and its 16 global features exactly as
EnergyCorrection.clustering_and_global_features does, and runs model_charged.predict (cluster with >= 1 track) or
model_neutral.predict.

Output per file: OUTDIR/<stem>.<scheme>.npz, one row per particle:
  ev (event row in the file), cl (cluster label; -1 = extra track of a multi-track cluster), charged,
  pid (0 e, 1 charged hadron, 2 neutral hadron, 3 photon, 4 muon; -1 = extra track, pion assumed),
  E_raw (sum of the cluster's hit energies), E (charged: |p| of the lowest-chi2 track, the mlpf calibrated_E;
  neutral: corrected energy), dir (unit vector: AtIP track direction, or ECAL-weighted hit centroid),
  p_trk (|p| of the chosen track), ntrk (tracks in the cluster), main (1 = particle of the heads, 0 = extra track)

  MLPF_REPO=<mlpf checkout> python energy_correction.py OUTDIR_OF_EXPORT OUTDIR --ckpt EC.ckpt [--shard 0/2]
"""
import argparse
import glob
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

MLPF = os.environ.get("MLPF_REPO")
if not MLPF:
    sys.exit("set MLPF_REPO to an mlpf checkout (the energy-correction heads are mlpf code)")
sys.path.insert(0, MLPF)
import dgl  # noqa: E402
from torch_scatter import scatter_add, scatter_mean  # noqa: E402
from src.models.energy_correction_NN_v1 import EnergyCorrection  # noqa: E402
from src.utils.post_clustering_features import (  # noqa: E402
    get_post_clustering_features, calculate_eta, calculate_phi)

# The configuration of the heads (the mlpf evaluation flags; is_muons is forced True in mlpf's train_lightning1.py).
EC_ARGS = dict(ILD=False, allegro=False, is_muons=True, add_track_chis=True, regress_pos=True,
               regress_unit_p=True, restrict_PID_charge=True, separate_PID_GATr=True,
               n_layers_PID_head=3, classify_pid_charged="", classify_pid_neutral="",
               ckpt_neutral=None, ckpt_charged=None, explain_ec=False, predict=True,
               use_gt_clusters=False, truth_tracking=False, PID_4_class=True)
M4 = {0: 0.00511, 1: 0.13957, 2: 0.939565, 3: 0.0, 4: 0.10566}   # mlpf particle_masses_4_class
M_PI = 0.13957


def _fast_batch_numbers(g):
    """Same output as EnergyCorrectionWrapper.obtain_batch_numbers (graph index per node) without
    dgl.unbatch."""
    n = g.batch_num_nodes()
    return torch.repeat_interleave(torch.arange(len(n)), n.cpu()).float()


def _fast_avg_hits_predict(self, x_global_features, graphs_new=None, explain=False):
    """Vectorised AverageHitsP.predict for the configuration used here (ecal_only=True, CLD layout,
    AVGHITS_HADRONIC_AWARE unset): identical arithmetic, but the per-graph ECAL/HCAL hit-count loop
    (O(n_graphs * n_nodes) on the GPU) is replaced by scatter sums. Like the original it zeroes, in
    place, the HCAL hit energies of clusters with > 5% ECAL hits."""
    assert self.ecal_only and not (self.ILD or self.allegro) and os.environ.get("AVGHITS_HADRONIC_AWARE", "0") == "0"
    h = graphs_new.ndata["h"]
    nn_ = graphs_new.batch_num_nodes()
    batch_idx = torch.repeat_interleave(torch.arange(len(nn_), device=h.device), nn_)
    n_ecal = scatter_add((h[:, 5] > 0).float(), batch_idx, dim=0, dim_size=len(nn_))
    n_hcal = scatter_add((h[:, 6] > 0).float(), batch_idx, dim=0, dim_size=len(nn_))
    mask_ecal_only = ((n_ecal / (n_hcal + n_ecal)) > 0.05)[batch_idx]
    xyz_hits = h[:, :3]
    E_hits = h[:, 8]
    E_hits[mask_ecal_only & (h[:, 6] > 0)] = 0
    weighted_avg_hits = scatter_add(xyz_hits * E_hits.unsqueeze(1), batch_idx, dim=0)
    E_total = scatter_add(E_hits, batch_idx, dim=0)
    p_direction = weighted_avg_hits / E_total.unsqueeze(1)
    p_tracks = torch.norm(p_direction, dim=1)
    p_direction = p_direction / torch.norm(p_direction, dim=1).unsqueeze(1)
    return p_tracks, p_direction, weighted_avg_hits / E_total.unsqueeze(1) * 3300


def patch_fast():
    import src.models.energy_correction_NN_v1 as ecm
    import src.layers.tools_for_regression as tfr
    ecm.EnergyCorrectionWrapper.obtain_batch_numbers = staticmethod(_fast_batch_numbers)
    tfr.AverageHitsP.predict = _fast_avg_hits_predict


def load_ec(ckpt, dev):
    main = SimpleNamespace(args=SimpleNamespace(**EC_ARGS), dev=dev)
    ec = EnergyCorrection(main)
    sd = torch.load(ckpt, map_location="cpu")["state_dict"]
    report = {}
    for pre, mod in (("ec_model_wrapper_charged.", ec.model_charged), ("ec_model_wrapper_neutral.", ec.model_neutral)):
        sub = {k[len(pre):]: v for k, v in sd.items() if k.startswith(pre)}
        r = mod.load_state_dict(sub, strict=False)
        report[pre] = (len(sub), list(r.missing_keys), list(r.unexpected_keys))
        mod.to(dev).eval()
    n = sum(v[0] for v in report.values())
    miss = sum(len(v[1]) for v in report.values()); unexp = sum(len(v[2]) for v in report.values())
    print(f"EC ckpt: loaded {n} tensors, missing {miss}, unexpected {unexp}", flush=True)
    for k, v in report.items():
        if v[1] or v[2]:
            print("  ", k, "missing", v[1], "unexpected", v[2])
    assert miss == 0 and unexp == 0
    return ec


def batched_graph(h, chi, pvtx, sizes, dev):
    """One DGL graph holding all clusters (no edges), batch info set as dgl.batch would."""
    g = dgl.graph(([], []), num_nodes=int(sizes.sum()), device=dev)
    g.ndata["h"] = torch.as_tensor(h, dtype=torch.float32, device=dev)
    g.ndata["chi_squared_tracks"] = torch.as_tensor(chi, dtype=torch.float32, device=dev)
    g.ndata["pos_pxpypz_at_vertex"] = torch.as_tensor(pvtx, dtype=torch.float32, device=dev)
    g.set_batch_num_nodes(torch.as_tensor(sizes, dtype=torch.int64, device=dev))
    g.set_batch_num_edges(torch.zeros(len(sizes), dtype=torch.int64, device=dev))
    return g


def global_features(graphs_new, sum_e, args):
    """EnergyCorrection.clustering_and_global_features, lines after obtain_clustering_for_matched_showers."""
    batch_idx = torch.repeat_interleave(torch.arange(graphs_new.batch_size, device=graphs_new.device),
                                        graphs_new.batch_num_nodes())
    graphs_new.ndata["h"][:, 0:3] = graphs_new.ndata["h"][:, 0:3] / 3300
    s = scatter_add(graphs_new.ndata["h"], batch_idx, dim=0)[batch_idx]
    graphs_new.ndata["h"] = torch.cat((graphs_new.ndata["h"], s), dim=1)
    f = get_post_clustering_features(graphs_new, sum_e, is_muons=args.is_muons, add_hit_chis=args.add_track_chis,
                                     ILD=args.ILD, allegro=args.allegro)
    avg = scatter_mean(graphs_new.ndata["h"], batch_idx, dim=0)[:, 0:3]
    eta, phi = calculate_eta(avg[:, 0], avg[:, 1], avg[:, 2]), calculate_phi(avg[:, 0], avg[:, 1])
    f = torch.cat((f, avg, eta.view(-1, 1), phi.view(-1, 1)), dim=1)
    f[~torch.isfinite(f)] = 0
    return f


@torch.no_grad()
def run_ec(ec, clusters, dev):
    """clusters: list of dict(h[n,10] mm, chi[n], pvtx[n,3], charged). Returns E, dir, pid arrays."""
    out_E = np.zeros(len(clusters)); out_dir = np.zeros((len(clusters), 3)); out_pid = np.zeros(len(clusters), int)
    for charged in (True, False):
        idx = [i for i, c in enumerate(clusters) if c["charged"] == charged]
        if not idx:
            continue
        sizes = np.array([len(clusters[i]["h"]) for i in idx])
        g = batched_graph(np.concatenate([clusters[i]["h"] for i in idx]),
                          np.concatenate([clusters[i]["chi"] for i in idx]),
                          np.concatenate([clusters[i]["pvtx"] for i in idx]), sizes, dev)
        sum_e = torch.as_tensor(np.array([clusters[i]["h"][:, 8].sum() for i in idx]), dtype=torch.float32, device=dev)
        f = global_features(g, sum_e, ec.args)
        mod = ec.model_charged if charged else ec.model_neutral
        E, pos, pid, _, _ = mod.predict(f, g)
        pids = np.array(ec.pids_charged if charged else ec.pids_neutral)[pid.float().argmax(1).cpu().numpy()]
        E = torch.clamp(E, min=0)                                  # pred_energy_corr[<0] = 0 in forward_correction
        out_E[idx] = E.cpu().numpy(); out_dir[idx] = pos.cpu().numpy(); out_pid[idx] = pids
    return out_E, out_dir, out_pid


def process_file(path, outdir, ec, schemes, dev, chunk):
    d = np.load(path)
    stem = os.path.basename(path)[:-4]
    no, to, nc = d["node_off"], d["trk_off"], d["n_calo"]
    h10, chi, tp = d["h10"], d["chi2"], d["tp"]
    for scheme in schemes:
        out = os.path.join(outdir, f"{stem}.{scheme}.npz")
        if os.path.exists(out):
            continue
        labs_all = d[scheme].astype(np.int64)
        rows = []          # (ev, cl, charged, pid, E_raw, E, dirx, diry, dirz, p_trk, ntrk, main)
        nev = len(nc)
        for c0 in range(0, nev, chunk):
            clusters, meta = [], []
            for e in range(c0, min(nev, c0 + chunk)):
                a, b, n_calo = no[e], no[e + 1], nc[e]
                h = h10[a:b]; ch = chi[a:b]; lab = labs_all[a:b]
                pv = np.zeros((b - a, 3)); pv[n_calo:] = tp[to[e]:to[e + 1]]
                for c in np.unique(lab[lab > 0]):
                    m = np.nonzero(lab == c)[0]
                    trk = m[m >= n_calo]
                    eraw = float(h[m, 8].sum())
                    if len(trk) == 0 and eraw <= 0:
                        continue
                    clusters.append(dict(h=h[m], chi=ch[m], pvtx=pv[m], charged=len(trk) > 0))
                    # tracks not chosen by the EC (it keeps only the lowest chi2/ndf track)
                    best = trk[np.argmin(ch[trk])] if len(trk) else -1
                    meta.append((e, c, eraw, best, [t for t in trk if t != best], pv))
            if not clusters:
                continue
            E, dirs, pids = run_ec(ec, clusters, dev)
            for (e, c, eraw, best, extra, pv), cl, Ei, di, pi in zip(meta, clusters, E, dirs, pids):
                ptrk = float(np.linalg.norm(pv[best])) if best >= 0 else 0.0
                rows.append((e, c, float(cl["charged"]), pi, eraw, Ei, *di, ptrk, 1 + len(extra) if best >= 0 else 0, 1))
                for t in extra:
                    p = pv[t]; pn = np.linalg.norm(p)
                    rows.append((e, -1, 1.0, -1, 0.0, np.sqrt(pn ** 2 + M_PI ** 2), *(p / pn), pn, 0, 0))
        r = np.array(rows, dtype=np.float64).reshape(-1, 12)
        np.savez(out + ".tmp.npz", ev=r[:, 0].astype(np.int32), cl=r[:, 1].astype(np.int32), charged=r[:, 2] > 0,
                 pid=r[:, 3].astype(np.int8), E_raw=r[:, 4], E=r[:, 5], dir=r[:, 6:9], p_trk=r[:, 9],
                 ntrk=r[:, 10].astype(np.int16), main=r[:, 11] > 0, event=d["event"], source=d["source"])
        os.replace(out + ".tmp.npz", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("indir"); ap.add_argument("outdir")
    ap.add_argument("--ckpt", required=True, help="Lightning checkpoint with the ec_model_wrapper_* heads")
    ap.add_argument("--schemes", default="pred,true"); ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50, help="events per EC forward")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th file starting at i")
    ap.add_argument("--no-fast", action="store_true", help="use the original (slow) mlpf helper loops")
    a = ap.parse_args()
    if not a.no_fast:
        patch_fast()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    os.makedirs(a.outdir, exist_ok=True)
    ec = load_ec(a.ckpt, dev)
    files = sorted(glob.glob(os.path.join(a.indir, "*.npz")))
    i, n = map(int, a.shard.split("/"))
    files = files[i::n]
    if a.max_files:
        files = files[:a.max_files]
    t0 = time.time()
    for k, f in enumerate(files, 1):
        process_file(f, a.outdir, ec, a.schemes.split(","), dev, a.chunk)
        print(f"{k}/{len(files)} {os.path.basename(f)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
