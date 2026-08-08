"""
ToxCast invitrodb v4.3 mc6-flag sensitivity analysis.

Requires the public invitrodb v4.3 winning-model summary with flags CSV.
Set INVITRODB_MC56 to the file path, or INVITRODB_SUMMARY_DIR to the folder
containing mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv.
"""
from __future__ import annotations

import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "tables"
FIG = ROOT / "figures"
DER = ROOT / "derived"


def resolve_mc56() -> Path:
    env_file = os.environ.get("INVITRODB_MC56")
    if env_file:
        return Path(env_file)
    env_dir = os.environ.get("INVITRODB_SUMMARY_DIR")
    if env_dir:
        return Path(env_dir) / "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv"
    # local sibling layout used during development
    sibling = ROOT.parent / "ToxCast" / "derived" / "summary_extract" / (
        "mc5-6_winning_model_fits-flags_invitrodbv4_3_AUG2024.csv"
    )
    return sibling


MC56 = resolve_mc56()
sys.path.insert(0, str(ROOT))
from figstyle import save_fig, apply_style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
DER.mkdir(parents=True, exist_ok=True)

FLAG_LABELS = {
    5: "Model directionality questionable",
    6: "Active only at highest conc above baseline",
    7: "Active with one conc (not highest) above baseline",
    8: "Inactive with multiple concs above baseline",
    9: "BMD > AC50 (high baseline variability)",
    10: "Noisy data",
    11: "Borderline",
    13: "Average replicates per conc < 2",
    14: "Concentrations tested < 4",
    15: "Gain-loss AC50 outside tested range",
    17: "Efficacy < 50%",
    18: "AC50 < lowest concentration tested",
    19: "Viability assay with gnls winning model",
    20: "No median responses above baseline",
}

DESIGN = {13, 14}
SEVERE = {5, 6, 7, 10, 11, 15, 17, 18, 19}
CONTEXT = {8, 9, 20}
HIT_THRESH = 0.9
USECOLS = ["chid", "casn", "chnm", "aeid", "hitc", "ac50", "mc6_flags", "flag.length"]


def flag_matrix(series: pd.Series) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Return (has_any_flag, {flag_id: bool array})."""
    n = len(series)
    s = series.fillna("").astype(str)
    s = s.str.replace("|", ",", regex=False).str.replace(";", ",", regex=False)
    has_any = np.zeros(n, dtype=bool)
    by_id: dict[int, np.ndarray] = {fid: np.zeros(n, dtype=bool) for fid in FLAG_LABELS}
    # empty / nan strings
    nonempty = (s.str.len() > 0) & (s.str.lower() != "nan")
    has_any[nonempty.to_numpy()] = True
    for fid in FLAG_LABELS:
        # match as whole token among comma-separated ints
        pat = rf"(?:^|,)\s*{fid}\s*(?:,|$)"
        by_id[fid] = s.str.contains(pat, regex=True, na=False).to_numpy()
    # recompute has_any from known ids OR original nonempty (unknown ids still count for P1)
    return has_any, by_id


def stream_aggregate(path: Path):
    n_rows = 0
    n_tested = 0
    n_active = 0
    flag_among_active = Counter()
    tier_among_active = Counter()
    chem_tested = Counter()
    chem_name: dict[int, str] = {}
    chem_casn: dict[int, str] = {}
    chem_active = {p: Counter() for p in ("P0", "P1", "P2", "P3")}
    chem_ac50_sum = {p: defaultdict(float) for p in ("P0", "P1", "P2", "P3")}
    chem_ac50_n = {p: Counter() for p in ("P0", "P1", "P2", "P3")}

    for ci, chunk in enumerate(
        pd.read_csv(path, usecols=USECOLS, chunksize=500_000, low_memory=False)
    ):
        chunk = chunk.dropna(subset=["chid", "aeid", "hitc"]).copy()
        if chunk.empty:
            continue
        chunk["chid"] = chunk["chid"].astype(np.int64)
        n_rows += len(chunk)
        n_tested += len(chunk)

        # names (first seen)
        for chid, casn, chnm in chunk[["chid", "casn", "chnm"]].drop_duplicates("chid").itertuples(
            index=False
        ):
            if chid not in chem_name:
                chem_name[chid] = "" if pd.isna(chnm) else str(chnm)
                chem_casn[chid] = "" if pd.isna(casn) else str(casn)

        vc = chunk["chid"].value_counts()
        for chid, cnt in vc.items():
            chem_tested[int(chid)] += int(cnt)

        is_hit = chunk["hitc"].to_numpy(dtype=float) >= HIT_THRESH
        n_active += int(is_hit.sum())
        has_any, by_id = flag_matrix(chunk["mc6_flags"])

        # flag prevalence among actives
        hit_idx = np.where(is_hit)[0]
        for fid, arr in by_id.items():
            flag_among_active[fid] += int(arr[hit_idx].sum())

        severe_m = np.zeros(len(chunk), dtype=bool)
        design_m = np.zeros(len(chunk), dtype=bool)
        context_m = np.zeros(len(chunk), dtype=bool)
        for fid in SEVERE:
            severe_m |= by_id[fid]
        for fid in DESIGN:
            design_m |= by_id[fid]
        for fid in CONTEXT:
            context_m |= by_id[fid]

        tier_among_active["severe"] += int((is_hit & severe_m).sum())
        tier_among_active["design"] += int((is_hit & design_m).sum())
        tier_among_active["context"] += int((is_hit & context_m).sum())
        tier_among_active["none"] += int((is_hit & ~has_any).sum())

        keep = {
            "P0": is_hit,
            "P1": is_hit & ~has_any,
            "P2": is_hit & ~severe_m,
            "P3": is_hit & ~design_m,
        }

        ac = chunk["ac50"].to_numpy(dtype=float)
        ac_ok = np.isfinite(ac) & (ac > 0)
        logac = np.full(len(chunk), np.nan)
        logac[ac_ok] = np.log10(ac[ac_ok])
        chids = chunk["chid"].to_numpy()

        for p, mask in keep.items():
            if not mask.any():
                continue
            sub = chids[mask]
            uniq, counts = np.unique(sub, return_counts=True)
            for u, c in zip(uniq, counts):
                chem_active[p][int(u)] += int(c)
            # mean of log10 AC50 via sum/count (median approximated later if needed;
            # for ranking we use mean log10 AC50 among retained actives for speed)
            m2 = mask & ac_ok
            if m2.any():
                subc = chids[m2]
                suba = logac[m2]
                # group sums
                order = np.argsort(subc)
                subc = subc[order]
                suba = suba[order]
                breaks = np.flatnonzero(np.r_[True, subc[1:] != subc[:-1], True])
                for i in range(len(breaks) - 1):
                    a, b = breaks[i], breaks[i + 1]
                    cid = int(subc[a])
                    chem_ac50_sum[p][cid] += float(suba[a:b].sum())
                    chem_ac50_n[p][cid] += int(b - a)

        if ci % 4 == 0:
            print(f"  streamed {n_rows:,} rows ...", flush=True)

    return {
        "n_rows": n_rows,
        "n_tested": n_tested,
        "n_active": n_active,
        "flag_among_active": flag_among_active,
        "tier_among_active": tier_among_active,
        "chem_tested": chem_tested,
        "chem_name": chem_name,
        "chem_casn": chem_casn,
        "chem_active": chem_active,
        "chem_ac50_sum": chem_ac50_sum,
        "chem_ac50_n": chem_ac50_n,
    }


def build_chem_table(agg) -> pd.DataFrame:
    rows = []
    for chid, n_test in agg["chem_tested"].items():
        row = {
            "chid": chid,
            "casn": agg["chem_casn"].get(chid, ""),
            "chnm": agg["chem_name"].get(chid, ""),
            "n_tested": n_test,
        }
        for p in ("P0", "P1", "P2", "P3"):
            na = agg["chem_active"][p][chid]
            row[f"n_active_{p}"] = na
            row[f"hit_rate_{p}"] = na / n_test if n_test else np.nan
            n_ac = agg["chem_ac50_n"][p][chid]
            if n_ac:
                row[f"mean_log10_ac50_{p}"] = agg["chem_ac50_sum"][p][chid] / n_ac
            else:
                row[f"mean_log10_ac50_{p}"] = np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    for p in ("P0", "P1", "P2", "P3"):
        df[f"rank_hitrate_{p}"] = df[f"hit_rate_{p}"].rank(ascending=False, method="average")
        df[f"rank_potency_{p}"] = df[f"mean_log10_ac50_{p}"].rank(
            ascending=True, method="average", na_option="keep"
        )
    return df


def jaccard_top(df: pd.DataFrame, col_a: str, col_b: str, n: int) -> float:
    a = set(df.nsmallest(n, col_a)["chid"])
    b = set(df.nsmallest(n, col_b)["chid"])
    if not a and not b:
        return np.nan
    return len(a & b) / len(a | b)


def stability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in ("P1", "P2", "P3"):
        r0 = df["rank_hitrate_P0"]
        rp = df[f"rank_hitrate_{p}"]
        mask = r0.notna() & rp.notna()
        rho, pval = stats.spearmanr(r0[mask], rp[mask])
        row = {
            "comparison": f"P0_vs_{p}",
            "n_chemicals": int(mask.sum()),
            "spearman_hitrate": rho,
            "spearman_pvalue": pval,
        }
        for n in (50, 100, 500):
            row[f"jaccard_top{n}_hitrate"] = jaccard_top(
                df, "rank_hitrate_P0", f"rank_hitrate_{p}", n
            )
        m2 = df["rank_potency_P0"].notna() & df[f"rank_potency_{p}"].notna()
        if m2.sum() > 10:
            rho2, _ = stats.spearmanr(
                df.loc[m2, "rank_potency_P0"], df.loc[m2, f"rank_potency_{p}"]
            )
            row["spearman_potency"] = rho2
            row["n_chemicals_potency"] = int(m2.sum())
            sub = df.loc[m2].copy()
            for n in (50, 100):
                row[f"jaccard_top{n}_potency"] = jaccard_top(
                    sub, "rank_potency_P0", f"rank_potency_{p}", n
                )
        else:
            row["spearman_potency"] = np.nan
            row["n_chemicals_potency"] = int(m2.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def top_movers(df: pd.DataFrame, n: int = 100) -> pd.DataFrame:
    top0 = set(df.nsmallest(n, "rank_hitrate_P0")["chid"])
    rows = []
    for p in ("P1", "P2"):
        topp = set(df.nsmallest(n, f"rank_hitrate_{p}")["chid"])
        for chid in top0 - topp:
            r = df.loc[df["chid"] == chid].iloc[0]
            rows.append(
                {
                    "policy": p,
                    "direction": "left_top100",
                    "chid": chid,
                    "casn": r["casn"],
                    "chnm": r["chnm"],
                    "hit_rate_P0": r["hit_rate_P0"],
                    "hit_rate_policy": r[f"hit_rate_{p}"],
                    "rank_P0": r["rank_hitrate_P0"],
                    "rank_policy": r[f"rank_hitrate_{p}"],
                }
            )
        for chid in topp - top0:
            r = df.loc[df["chid"] == chid].iloc[0]
            rows.append(
                {
                    "policy": p,
                    "direction": "entered_top100",
                    "chid": chid,
                    "casn": r["casn"],
                    "chnm": r["chnm"],
                    "hit_rate_P0": r["hit_rate_P0"],
                    "hit_rate_policy": r[f"hit_rate_{p}"],
                    "rank_P0": r["rank_hitrate_P0"],
                    "rank_policy": r[f"rank_hitrate_{p}"],
                }
            )
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, stab: pd.DataFrame, curve_counts: dict):
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))

    ax = axes[0]
    labels = ["All hits", "No flags", "No severe", "No design"]
    policies = ["P0", "P1", "P2", "P3"]
    vals = [curve_counts[p] for p in policies]
    colors = ["#1f4e79", "#c45c26", "#2e7d4f", "#6b5b95"]
    ax.bar(labels, vals, color=colors, width=0.72)
    ax.set_ylabel("Active curves (hitc ≥ 0.9)")
    ax.set_title("A  Active curves retained")
    ax.tick_params(axis="x", rotation=15)
    ymax = max(vals) * 1.15
    ax.set_ylim(0, ymax)
    for i, v in enumerate(vals):
        ax.text(i, v + ymax * 0.015, f"{v/1e3:.0f}k", ha="center", va="bottom", fontsize=8)

    ax = axes[1]
    xs = np.arange(3)
    width = 0.25
    for i, n in enumerate((50, 100, 500)):
        ys = [
            float(stab.loc[stab["comparison"] == f"P0_vs_{p}", f"jaccard_top{n}_hitrate"].iloc[0])
            for p in ("P1", "P2", "P3")
        ]
        ax.bar(xs + (i - 1) * width, ys, width=width, label=f"Top {n}")
    ax.set_xticks(xs)
    ax.set_xticklabels(["vs no flags", "vs no severe", "vs no design"])
    ax.set_ylabel("Jaccard overlap with P0")
    ax.set_ylim(0, 1.05)
    ax.set_title("B  Top-list stability (hit rate)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    x = df["hit_rate_P0"].to_numpy()
    y = df["hit_rate_P2"].to_numpy()
    if len(df) > 8000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(df), size=8000, replace=False)
        x, y = x[idx], y[idx]
    ax.scatter(x, y, s=6, alpha=0.25, c="#1f4e79", linewidths=0)
    lim = float(max(np.nanmax(x), np.nanmax(y))) * 1.02
    ax.plot([0, lim], [0, lim], color="#666666", lw=0.8, ls="--")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Hit rate (all hits, P0)")
    ax.set_ylabel("Hit rate (no severe flags, P2)")
    ax.set_title("C  Chemical hit rates: P0 vs P2")

    fig.tight_layout()
    save_fig(fig, "F1_main", FIG)
    plt.close(fig)


def main():
    print("Streaming", MC56)
    if not MC56.exists():
        raise SystemExit(f"Missing {MC56}")

    agg = stream_aggregate(MC56)
    print(
        f"Done stream: rows={agg['n_rows']:,} tested={agg['n_tested']:,} "
        f"active={agg['n_active']:,} chemicals={len(agg['chem_tested']):,}"
    )

    curve_counts = {p: int(sum(agg["chem_active"][p].values())) for p in ("P0", "P1", "P2", "P3")}

    t1 = pd.DataFrame(
        [
            {
                "mc6_mthd_id": fid,
                "flag": FLAG_LABELS.get(fid, f"unknown_{fid}"),
                "tier": (
                    "severe"
                    if fid in SEVERE
                    else "design"
                    if fid in DESIGN
                    else "context"
                    if fid in CONTEXT
                    else "other"
                ),
                "n_active_curves_with_flag": cnt,
                "pct_of_actives": 100 * cnt / agg["n_active"] if agg["n_active"] else np.nan,
            }
            for fid, cnt in agg["flag_among_active"].most_common()
        ]
    )
    t1.to_csv(TAB / "T1_flag_prevalence_among_actives.csv", index=False)

    pd.DataFrame(
        [
            {
                "tier": k,
                "n_active_curves": v,
                "pct_of_actives": 100 * v / agg["n_active"],
            }
            for k, v in agg["tier_among_active"].items()
        ]
    ).to_csv(TAB / "T1b_flag_tiers_among_actives.csv", index=False)

    df = build_chem_table(agg)
    df.to_csv(TAB / "T0_chemical_hit_rates_by_policy.csv", index=False)

    stab = stability(df)
    stab.to_csv(TAB / "T2_ranking_stability.csv", index=False)

    top0 = set(df.nsmallest(100, "rank_hitrate_P0")["chid"])
    top_summary = []
    for p in ("P1", "P2", "P3"):
        topp = set(df.nsmallest(100, f"rank_hitrate_{p}")["chid"])
        top_summary.append(
            {
                "comparison": f"P0_vs_{p}",
                "top100_retained": len(top0 & topp),
                "top100_left": len(top0 - topp),
                "top100_entered": len(topp - top0),
            }
        )
    pd.DataFrame(top_summary).to_csv(TAB / "T2b_top100_churn.csv", index=False)

    top_movers(df, 100).to_csv(TAB / "T3_top100_movers.csv", index=False)

    pol = pd.DataFrame(
        [
            {
                "policy": p,
                "label": lab,
                "n_active_curves": curve_counts[p],
                "pct_of_P0_actives": 100 * curve_counts[p] / max(curve_counts["P0"], 1),
                "n_chemicals_with_ge1_active": int((df[f"n_active_{p}"] >= 1).sum()),
            }
            for p, lab in [
                ("P0", "All hits"),
                ("P1", "Drop any flag"),
                ("P2", "Drop severe flags"),
                ("P3", "Drop design flags"),
            ]
        ]
    )
    pol.to_csv(TAB / "T0b_policy_active_totals.csv", index=False)

    make_figure(df, stab, curve_counts)

    lines = [
        "ToxCast mc6-flag sensitivity (invitrodb v4.3)",
        f"Curve rows used: {agg['n_rows']:,}",
        f"Active curves (hitc>=0.9): {agg['n_active']:,}",
        f"Chemicals: {len(df):,}",
        "",
        "Active curves retained:",
    ]
    for _, r in pol.iterrows():
        lines.append(
            f"  {r['policy']} ({r['label']}): {r['n_active_curves']:,} "
            f"({r['pct_of_P0_actives']:.1f}% of P0); "
            f"chems with >=1 active: {r['n_chemicals_with_ge1_active']:,}"
        )
    lines.append("")
    lines.append("Ranking stability (hit-rate ranks):")
    for _, r in stab.iterrows():
        lines.append(
            f"  {r['comparison']}: Spearman={r['spearman_hitrate']:.3f}; "
            f"Jaccard top50/100/500="
            f"{r['jaccard_top50_hitrate']:.3f}/"
            f"{r['jaccard_top100_hitrate']:.3f}/"
            f"{r['jaccard_top500_hitrate']:.3f}"
        )
    lines.append("")
    lines.append("Top-100 churn:")
    for row in top_summary:
        lines.append(
            f"  {row['comparison']}: retained={row['top100_retained']}, "
            f"left={row['top100_left']}, entered={row['top100_entered']}"
        )
    lines.append("")
    lines.append("Top flags among actives:")
    for _, r in t1.head(8).iterrows():
        lines.append(
            f"  id={int(r['mc6_mthd_id'])} [{r['tier']}] {r['flag']}: "
            f"{int(r['n_active_curves_with_flag']):,} ({r['pct_of_actives']:.1f}%)"
        )
    (DER / "RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nWrote tables/, figures/F1_main.*, derived/RESULTS.txt")


if __name__ == "__main__":
    main()
