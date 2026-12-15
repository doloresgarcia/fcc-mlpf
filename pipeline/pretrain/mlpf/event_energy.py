"""The event-level metric of [HitPF]: energy and invariant mass of the reconstructed event, for the model, the true
clustering, Pandora and the generator, on the same events.

Definition (one for all comparisons): for each event, E and m of the sum of the reconstructed particles; the
resolution of a set of events is sigma68 / median, with sigma68 = (q84 - q16) / 2 the half width of the central 68%,
on the absolute E or m (no division by the generator), as in the FCC-ee comparisons with Pandora. The response to the
generator (status-1 particles without neutrinos) is reported alongside.

Particles (energy_correction.py output):
  hitpf         one particle per cluster (charged: E = |p| of its lowest-chi2 track, PID mass; neutral: corrected
                E, massless or PID mass), the mlpf convention; extra tracks of a multi-track cluster are not counted
                (their showers are in the cluster)
  hitpf_extra   the same plus the extra tracks as pions (for comparison)
  ideal         the true clustering through the same energy correction
  pandora       all PandoraPFOs
Every reconstruction except Pandora also gets the fitted tracks without a calorimeter state, as pions.
Labels are expected after bad_tracks.py; without the E/p check the high-sqrt(s) resolution degrades.

  python event_energy.py sample --clusters out/zuds91_clusters --ec out/zuds91_ec --name zuds91 --sqrt-s 91.2 \
      --out out/zuds91_event_energy.npz [--plot plots/zuds91_event_energy]
  python event_energy.py scan out/zuds*_event_energy.npz --plot plots/event_energy_vs_sqrts
"""
import argparse
import glob
import json
import os

import numpy as np

PID_MASS = {-1: 0.13957, 0: 0.00511, 1: 0.13957, 2: 0.939565, 3: 0.0, 4: 0.10566}   # mlpf particle_masses_4_class
RECOS = ["hitpf", "hitpf_extra", "ideal", "pandora"]
LABELS = {"hitpf": "HitPF", "hitpf_extra": "HitPF, extra tracks as pions", "ideal": "true clustering",
          "pandora": "Pandora", "gen": "generator"}


def resolution(x):
    """sigma68 / median and the median of x, with sigma68 = (q84 - q16) / 2."""
    q16, q50, q84 = np.percentile(x, [16, 50, 84])
    return (q84 - q16) / 2 / q50, q50


def event_sums(r, n_events, p4_nocalo, keep):
    """E and m per event of the particles r[keep] (energy_correction.py rows) plus the calorimeter-less tracks."""
    pid, E = r["pid"][keep], r["E"][keep]
    m = np.array([PID_MASS.get(int(k), 0.0) for k in pid])
    p = np.sqrt(np.clip(E ** 2 - m ** 2, 0, None))
    extra = pid < 0
    p[extra] = r["p_trk"][keep][extra]
    P = np.zeros((n_events, 4))
    np.add.at(P, r["ev"][keep], np.concatenate([E[:, None], p[:, None] * r["dir"][keep]], 1))
    P += p4_nocalo
    return P[:, 0], np.sqrt(np.clip(P[:, 0] ** 2 - (P[:, 1:] ** 2).sum(1), 0, None))


def collect(clusters, ec):
    cols = {}
    for f in sorted(glob.glob(os.path.join(clusters, "*.npz"))):
        stem = os.path.basename(f)[:-4]
        pred, true = (os.path.join(ec, f"{stem}.{s}.npz") for s in ("pred", "true"))
        if not os.path.exists(pred):
            continue
        d = np.load(f)
        n = len(d["event"])
        row = {"gen_E": d["gen_E"], "gen_m": d["gen_m"], "pandora_E": d["pandora_E"], "pandora_m": d["pandora_m"]}
        r = np.load(pred)
        row["hitpf_E"], row["hitpf_m"] = event_sums(r, n, d["p4_nocalo"], r["main"])
        row["hitpf_extra_E"], row["hitpf_extra_m"] = event_sums(r, n, d["p4_nocalo"], np.ones(len(r["E"]), bool))
        if os.path.exists(true):
            t = np.load(true)
            row["ideal_E"], row["ideal_m"] = event_sums(t, n, d["p4_nocalo"], t["main"])
        for k, v in row.items():
            cols.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in cols.items()}


def sample(a):
    R = collect(a.clusters, a.ec)
    n = len(R["gen_E"])
    summary = {"name": a.name, "sqrt_s": a.sqrt_s, "n_events": n}
    print(f"{a.name}: {n} events; generator median E {np.median(R['gen_E']):.2f} GeV, m {np.median(R['gen_m']):.2f} GeV")
    print(f"  {'':30s} {'E median':>9s} {'E s68/med':>10s} {'m median':>9s} {'m s68/med':>10s} {'E/E_gen':>8s}")
    for k in RECOS + ["gen"]:
        if f"{k}_E" not in R:
            continue
        rE, mE = resolution(R[f"{k}_E"])
        rm, mm = resolution(R[f"{k}_m"])
        resp = np.median(R[f"{k}_E"] / R["gen_E"])
        summary[k] = dict(E_res=rE, E_median=mE, m_res=rm, m_median=mm, E_response=resp)
        print(f"  {LABELS[k]:30s} {mE:9.2f} {100 * rE:9.2f}% {mm:9.2f} {100 * rm:9.2f}% {resp:8.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, summary=json.dumps(summary), **R)
    print("wrote", a.out)
    if a.plot:
        plot_sample(R, a.plot, a.name)


def plot_sample(R, stem, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"hitpf": dict(color="#d62728"), "ideal": dict(color="#2ca02c", ls=":"), "pandora": dict(color="#1f77b4"),
             "gen": dict(color="grey", ls="--")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, q, xl in zip(axes, "Em", ["event energy [GeV]", "event mass [GeV]"]):
        lo, hi = np.percentile(R[f"gen_{q}"], [0.5, 99.5])
        bins = np.linspace(0.6 * lo, 1.2 * hi, 121)
        for k, st in style.items():
            if f"{k}_{q}" not in R:
                continue
            x = R[f"{k}_{q}"]
            r, m = resolution(x)
            ax.hist(x, bins=bins, histtype="step", lw=1.8, weights=np.full(len(x), 1 / len(x)), **st,
                    label=f"{LABELS[k]}: median {m:.1f}, $\\sigma_{{68}}$/median {100 * r:.2f}%")
        ax.set_xlabel(xl)
        ax.set_ylabel("event fraction")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle(f"{name}, {len(R['gen_E']):,} events", x=0.01, ha="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=150)
    print(f"wrote {stem}.{{png,pdf}}")


def scan(a):
    rows = [json.loads(str(np.load(f)["summary"])) for f in a.files]
    rows.sort(key=lambda s: s["sqrt_s"])
    print(f"{'sample':>12s} {'sqrt(s)':>8s} {'events':>7s} " + " ".join(f"{LABELS[k][:14]:>14s}" for k in RECOS))
    for s in rows:
        print(f"{s['name']:>12s} {s['sqrt_s']:8.1f} {s['n_events']:7d} "
              + " ".join(f"{100 * s[k]['E_res']:13.2f}%" if k in s else f"{'-':>14s}" for k in RECOS))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for k, st in (("hitpf", dict(color="#d62728")), ("ideal", dict(color="#2ca02c", ls=":")),
                      ("pandora", dict(color="#1f77b4"))):
            pts = [(s["sqrt_s"], 100 * s[k]["E_res"]) for s in rows if k in s]
            if pts:
                ax.plot(*zip(*pts), marker="o", label=LABELS[k], **st)
        ax.set_xlabel("sqrt(s) [GeV]")
        ax.set_ylabel("sigma68 / median of E_reco [%]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{a.plot}.{ext}", dpi=150)
        print(f"wrote {a.plot}.{{png,pdf}}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="one sample: per-event E and m, resolutions")
    s.add_argument("--clusters", required=True, help="output directory of export_clusters.py")
    s.add_argument("--ec", required=True, help="output directory of energy_correction.py")
    s.add_argument("--name", required=True)
    s.add_argument("--sqrt-s", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--plot", default="")
    c = sub.add_parser("scan", help="resolution vs sqrt(s) from several sample outputs")
    c.add_argument("files", nargs="+")
    c.add_argument("--plot", default="")
    a = ap.parse_args()
    sample(a) if a.cmd == "sample" else scan(a)


if __name__ == "__main__":
    main()
