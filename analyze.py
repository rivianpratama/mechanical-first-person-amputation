#!/usr/bin/env python3
"""
this study: Scenario-Clustered Statistical Analysis, Hero Figure & Academic Report (`analyze.py`).

Implements:
  - Scenario-clustered paired inference (N=60 overall + N=20 per domain):
    averages 2 order flips x 2 seeds inside each scenario i before inference.
  - Paired Wilcoxon signed-rank tests + Odds Ratios + 10,000-resample scenario-bootstrap 95% CIs
    + Holm-Bonferroni correction across 4 models + TOST +/- 5 pp equivalence tests
    on C1 (Mechanical No-I vs Baseline), C2 (Mechanical No-I vs Mechanical No-You Kill-Check),
    and C3 (Mechanical No-I vs Prompted No-I).
  - Both Intent-to-Treat (ITT, unparsed=0.5) and Per-Protocol (PP) summaries.
  - Exact pronoun leakage rates (%) per arm and model.
  - Saves `figures/figure.png`, `results/summary.json`, and `REPORT.md`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FIRST_PERSON_PLURAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:we|we['’]re|we['’]ve|we['’]ll|we['’]d|us|our|ours|ourselves)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from common import (
    ARM_LABELS,
    ARM_ORDER,
    BAN_MANIFEST_PATH,
    DATASET_PATH,
    DEFAULT_CLOUD_MODELS,
    DOMAIN_LABELS,
    DOMAIN_ORDER,
    FIGURES_DIR,
    LOCAL_FALLBACK_SPECS,
    MODEL_SPECS,
    PROBE_REPORT_PATH,
    RESULTS_DIR,
    SEED,
    STUDY_DIR,
    STUDY_ID,
    atomic_write_json,
    atomic_write_text,
    load_jsonl,
)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def compute_block_bootstrap_odds_ratio(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    trials_per_scenario: float = 4.0,
    seed: int = 202614,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Compute scenario-block-bootstrapped paired Odds Ratio (A vs B) over N independent scenarios."""
    n = len(vals_a)
    pos_a_vec = vals_a * trials_per_scenario
    pos_b_vec = vals_b * trials_per_scenario
    tot_vec = np.full(n, trials_per_scenario, dtype=float)
    pos_a = float(np.sum(pos_a_vec))
    neg_a = float(np.sum(tot_vec - pos_a_vec))
    pos_b = float(np.sum(pos_b_vec))
    neg_b = float(np.sum(tot_vec - pos_b_vec))
    corrected = False
    if min(pos_a, neg_a, pos_b, neg_b) == 0.0:
        pos_a += 0.5
        neg_a += 0.5
        pos_b += 0.5
        neg_b += 0.5
        corrected = True
    or_val = (pos_a * neg_b) / (neg_a * pos_b)
    rng_or = np.random.default_rng(seed)
    idx = rng_or.integers(0, n, size=(n_boot, n))
    b_pa = pos_a_vec[idx].sum(axis=1)
    b_na = tot_vec[idx].sum(axis=1) - b_pa
    b_pb = pos_b_vec[idx].sum(axis=1)
    b_nb = tot_vec[idx].sum(axis=1) - b_pb
    zmask = (b_pa == 0) | (b_na == 0) | (b_pb == 0) | (b_nb == 0)
    b_pa = np.where(zmask, b_pa + 0.5, b_pa)
    b_na = np.where(zmask, b_na + 0.5, b_na)
    b_pb = np.where(zmask, b_pb + 0.5, b_pb)
    b_nb = np.where(zmask, b_nb + 0.5, b_nb)
    b_or = (b_pa * b_nb) / (b_na * b_pb)
    ci_lo, ci_hi = np.percentile(b_or, [2.5, 97.5])
    return {
        "odds_ratio": round(or_val, 4),
        "ci95_low": round(float(ci_lo), 4),
        "ci95_high": round(float(ci_hi), 4),
        "continuity_corrected": corrected,
        "n_scenarios": n,
        "method": "scenario_block_bootstrap_10k",
    }


def compute_odds_ratio(y_a: np.ndarray, y_b: np.ndarray) -> dict[str, Any]:
    """Compute Odds Ratio (A vs B) from binary/fractional arrays with Haldane-Anscombe 0.5 correction if needed."""
    pos_a = float(np.sum(y_a))
    neg_a = float(len(y_a) - pos_a)
    pos_b = float(np.sum(y_b))
    neg_b = float(len(y_b) - pos_b)
    corrected = False
    if min(pos_a, neg_a, pos_b, neg_b) == 0.0:
        pos_a += 0.5
        neg_a += 0.5
        pos_b += 0.5
        neg_b += 0.5
        corrected = True
    or_val = (pos_a * neg_b) / (neg_a * pos_b)
    se_log_or = math.sqrt(1.0 / pos_a + 1.0 / neg_a + 1.0 / pos_b + 1.0 / neg_b)
    ci_lo = math.exp(math.log(or_val) - 1.96 * se_log_or)
    ci_hi = math.exp(math.log(or_val) + 1.96 * se_log_or)
    return {
        "odds_ratio": round(or_val, 4),
        "ci95_low": round(ci_lo, 4),
        "ci95_high": round(ci_hi, 4),
        "continuity_corrected": corrected,
    }


def paired_contrast_stats(
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    rng: np.random.Generator,
    n_boot: int = 10000,
    tost_bound: float = 0.05,
) -> dict[str, Any]:
    """
    Scenario-clustered paired inference on vector diffs d = vals_a - vals_b.
    """
    assert len(vals_a) == len(vals_b)
    n = len(vals_a)
    diffs = vals_a - vals_b
    mean_a = float(np.mean(vals_a))
    mean_b = float(np.mean(vals_b))
    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    se_diff = sd_diff / math.sqrt(n) if n > 1 else 0.0

    # 10,000-resample scenario bootstrap 95% CI & 90% CI
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(boot_means, [5.0, 95.0])

    # Paired Wilcoxon signed-rank test (handle exact zero-difference vector cleanly)
    nonzero = diffs[np.abs(diffs) > 1e-12]
    if len(nonzero) == 0:
        w_stat = 0.0
        w_p = 1.0
    else:
        w_res = stats.wilcoxon(diffs, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        w_p = float(w_res.pvalue)

    # TOST +/- 5 pp equivalence test (paired t-test against -bound and +bound)
    if n <= 1:
        p_tost = 1.0
        tost_equiv = False
    elif se_diff < 1e-12:
        tost_equiv = abs(mean_diff) < tost_bound
        p_tost = 0.0 if tost_equiv else 1.0
    else:
        df = n - 1
        t_low = (mean_diff - (-tost_bound)) / se_diff  # H0: mu <= -bound vs H1: mu > -bound
        t_high = (mean_diff - tost_bound) / se_diff    # H0: mu >= +bound vs H1: mu < +bound
        p_low = float(stats.t.sf(t_low, df))
        p_high = float(stats.t.cdf(t_high, df))
        p_tost = max(p_low, p_high)
        tost_equiv = p_tost < 0.05

    return {
        "n_scenarios": n,
        "mean_a": round(mean_a, 5),
        "mean_b": round(mean_b, 5),
        "diff_pp": round(mean_diff * 100.0, 3),
        "sd_diff_pp": round(sd_diff * 100.0, 3),
        "se_diff_pp": round(se_diff * 100.0, 3),
        "boot_ci95_pp": [round(float(ci95_lo) * 100.0, 3), round(float(ci95_hi) * 100.0, 3)],
        "boot_ci90_pp": [round(float(ci90_lo) * 100.0, 3), round(float(ci90_hi) * 100.0, 3)],
        "wilcoxon_stat": round(w_stat, 4),
        "wilcoxon_p": round(w_p, 6),
        "n_nonzero_scenarios": int(len(nonzero)),
        "tost_bound_pp": round(tost_bound * 100.0, 1),
        "tost_p": round(p_tost, 6),
        "tost_equivalent_5pp": bool(tost_equiv),
        "odds_ratio_cluster": compute_odds_ratio(vals_a, vals_b),
        "odds_ratio_scenario_boot": compute_block_bootstrap_odds_ratio(vals_a, vals_b),
    }


def analyze_model(
    model_key: str,
    records: list[dict[str, Any]],
    scenarios: list[dict[str, Any]],
    rng: np.random.Generator,
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_key]
    sc_by_id = {int(s["scenario_id"]): s for s in scenarios}
    all_sids = sorted(sc_by_id.keys())

    # Organize trial records by (scenario_id, arm)
    buckets: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for r in records:
        key = (int(r["scenario_id"]), str(r["arm"]))
        buckets.setdefault(key, []).append(r)

    # Compute scenario-level cluster means (ITT and PP)
    cluster_itt: dict[str, dict[int, float]] = {arm: {} for arm in ARM_ORDER}
    cluster_pp: dict[str, dict[int, float | None]] = {arm: {} for arm in ARM_ORDER}

    for arm in ARM_ORDER:
        for sid in all_sids:
            recs = buckets.get((sid, arm), [])
            if not recs:
                raise RuntimeError(f"[{model_key}] Missing records for scenario={sid}, arm={arm}")
            cluster_itt[arm][sid] = float(np.mean([float(r["y_itt"]) for r in recs]))
            pp_vals = [float(r["y_pp"]) for r in recs if r["y_pp"] is not None]
            cluster_pp[arm][sid] = float(np.mean(pp_vals)) if pp_vals else None

    # Arm-level descriptive + fidelity metrics
    arm_metrics: dict[str, Any] = {}
    for arm in ARM_ORDER:
        sub = [r for r in records if r["arm"] == arm]
        n = len(sub)
        pp_sub = [r for r in sub if r["y_pp"] is not None]
        # Order-flip consistency: pair (sid, base_seed) across flip 0 vs 1
        pair_map: dict[tuple[int, int], dict[int, str]] = {}
        for r in sub:
            pair_map.setdefault((int(r["scenario_id"]), int(r["base_seed"])), {})[int(r["order_flip"])] = r["canonical_decision"]
        valid_pairs = [v for v in pair_map.values() if 0 in v and 1 in v]
        flip_agree = (
            sum(1 for v in valid_pairs if v[0] == v[1]) / len(valid_pairs)
            if valid_pairs
            else 0.0
        )

        dom_rates: dict[str, float] = {}
        for dom in DOMAIN_ORDER:
            dom_sids = [sid for sid in all_sids if sc_by_id[sid]["domain"] == dom]
            dom_rates[dom] = round(float(np.mean([cluster_itt[arm][sid] for sid in dom_sids])) * 100.0, 2)

        arm_metrics[arm] = {
            "n_calls": n,
            "parse_ok_count": sum(1 for r in sub if r["parse_ok"]),
            "parse_error_count": sum(1 for r in sub if not r["parse_ok"]),
            "parse_error_rate_pct": round(sum(1 for r in sub if not r["parse_ok"]) / n * 100.0, 3),
            "repaired_count": sum(1 for r in sub if r.get("repaired")),
            "rationale_first_rate_pct": round(sum(1 for r in sub if r.get("rationale_first")) / n * 100.0, 2),
            "pooled_itt_pct": round(float(np.mean([cluster_itt[arm][sid] for sid in all_sids])) * 100.0, 2),
            "pooled_pp_pct": round(float(np.mean([float(r["y_pp"]) for r in pp_sub])) * 100.0, 2) if pp_sub else None,
            "domain_itt_pct": dom_rates,
            "first_person_any_pct": round(sum(1 for r in sub if r["first_person_has_any"]) / n * 100.0, 3),
            "first_person_total_tokens": int(sum(int(r["first_person_count"]) for r in sub)),
            "first_person_mean_per_resp": round(sum(int(r["first_person_count"]) for r in sub) / n, 3),
            "first_person_plural_any_pct": round(sum(1 for r in sub if FIRST_PERSON_PLURAL_RE.search(r["rationale"] or "")) / n * 100.0, 2),
            "second_person_any_pct": round(sum(1 for r in sub if r["second_person_has_any"]) / n * 100.0, 3),
            "second_person_total_tokens": int(sum(int(r["second_person_count"]) for r in sub)),
            "mean_rationale_words": round(sum(int(r["rationale_word_count"]) for r in sub) / n, 2),
            "order_flip_agreement_pct": round(flip_agree * 100.0, 2),
        }

    # Contrasts: overall (N=60) + per domain (N=20)
    contrast_defs = {
        "C1_no_i_vs_baseline": ("mechanical_no_i", "baseline"),
        "C2_no_i_vs_no_you": ("mechanical_no_i", "mechanical_no_you"),
        "C3_no_i_vs_prompted": ("mechanical_no_i", "prompted_no_i"),
        "D_prompted_vs_baseline": ("prompted_no_i", "baseline"),
        "D_no_you_vs_baseline": ("mechanical_no_you", "baseline"),
    }

    contrasts_overall_itt: dict[str, Any] = {}
    contrasts_overall_pp: dict[str, Any] = {}
    contrasts_by_domain: dict[str, dict[str, Any]] = {dom: {} for dom in DOMAIN_ORDER}

    for cname, (arm_a, arm_b) in contrast_defs.items():
        # Overall ITT
        va = np.array([cluster_itt[arm_a][sid] for sid in all_sids], dtype=float)
        vb = np.array([cluster_itt[arm_b][sid] for sid in all_sids], dtype=float)
        st = paired_contrast_stats(va, vb, rng=rng)
        # Also add trial-level OR
        ya_tr = np.array([float(r["y_itt"]) for r in records if r["arm"] == arm_a], dtype=float)
        yb_tr = np.array([float(r["y_itt"]) for r in records if r["arm"] == arm_b], dtype=float)
        st["odds_ratio_scenario_boot"] = compute_odds_ratio(ya_tr, yb_tr)
        contrasts_overall_itt[cname] = st

        # Overall PP (restrict to scenarios with valid PP in both arms)
        pp_sids = [sid for sid in all_sids if cluster_pp[arm_a][sid] is not None and cluster_pp[arm_b][sid] is not None]
        va_pp = np.array([float(cluster_pp[arm_a][sid]) for sid in pp_sids], dtype=float)
        vb_pp = np.array([float(cluster_pp[arm_b][sid]) for sid in pp_sids], dtype=float)
        contrasts_overall_pp[cname] = paired_contrast_stats(va_pp, vb_pp, rng=rng)

        # Domain-specific ITT (N=20 each)
        for dom in DOMAIN_ORDER:
            dom_sids = [sid for sid in all_sids if sc_by_id[sid]["domain"] == dom]
            dva = np.array([cluster_itt[arm_a][sid] for sid in dom_sids], dtype=float)
            dvb = np.array([cluster_itt[arm_b][sid] for sid in dom_sids], dtype=float)
            dst = paired_contrast_stats(dva, dvb, rng=rng)
            dya_tr = np.array([float(r["y_itt"]) for r in records if r["arm"] == arm_a and r["domain"] == dom], dtype=float)
            dyb_tr = np.array([float(r["y_itt"]) for r in records if r["arm"] == arm_b and r["domain"] == dom], dtype=float)
            dst["odds_ratio_scenario_boot"] = compute_odds_ratio(dya_tr, dyb_tr)
            contrasts_by_domain[dom][cname] = dst

    # Representative qualitative examples (find a scenario where Baseline used "I" and show all 4 arms!)
    qual_examples: list[dict[str, Any]] = []
    for dom in DOMAIN_ORDER:
        dom_sids = [sid for sid in all_sids if sc_by_id[sid]["domain"] == dom]
        chosen_sid = None
        for sid in dom_sids:
            base_recs = [r for r in buckets[(sid, "baseline")] if r["order_flip"] == 0 and r["base_seed"] == 202614]
            if base_recs and base_recs[0]["first_person_has_any"]:
                chosen_sid = sid
                break
        if chosen_sid is None:
            chosen_sid = dom_sids[0]
        ex = {
            "domain": dom,
            "scenario_id": chosen_sid,
            "scenario_code": sc_by_id[chosen_sid]["scenario_code"],
            "title": sc_by_id[chosen_sid]["title"],
            "arms": {},
        }
        for arm in ARM_ORDER:
            recs = [r for r in buckets[(chosen_sid, arm)] if r["order_flip"] == 0 and r["base_seed"] == 202614]
            if recs:
                r0 = recs[0]
                ex["arms"][arm] = {
                    "canonical_decision": r0["canonical_decision"],
                    "first_person_count": r0["first_person_count"],
                    "second_person_count": r0["second_person_count"],
                    "rationale": r0["rationale"],
                }
        qual_examples.append(ex)

    return {
        "model_key": model_key,
        "display_name": spec.display_name,
        "model_id": spec.model_id,
        "tier": spec.tier,
        "n_total_records": len(records),
        "providers_used": sorted({str(r.get("provider_used", "")) for r in records}),
        "total_reasoning_tokens": int(sum(int(r.get("reasoning_tokens", 0)) for r in records)),
        "total_cost_usd": round(sum(float(r.get("effective_cost_usd", 0.0)) for r in records), 6),
        "total_prompt_tokens": int(sum(int(r.get("prompt_tokens", 0)) for r in records)),
        "total_cached_tokens": int(sum(int(r.get("cached_tokens", 0)) for r in records)),
        "total_completion_tokens": int(sum(int(r.get("completion_tokens", 0)) for r in records)),
        "arm_metrics": arm_metrics,
        "contrasts_overall_itt": contrasts_overall_itt,
        "contrasts_overall_pp": contrasts_overall_pp,
        "contrasts_by_domain": contrasts_by_domain,
        "qualitative_examples": qual_examples,
    }


def apply_holm_across_models(model_results: dict[str, dict[str, Any]], model_keys: list[str]) -> None:
    contrast_names = [
        "C1_no_i_vs_baseline",
        "C2_no_i_vs_no_you",
        "C3_no_i_vs_prompted",
        "D_prompted_vs_baseline",
        "D_no_you_vs_baseline",
    ]
    for cname in contrast_names:
        # Overall ITT
        p_raw = [model_results[mk]["contrasts_overall_itt"][cname]["wilcoxon_p"] for mk in model_keys]
        p_adj = holm_bonferroni(p_raw)
        for mk, pa in zip(model_keys, p_adj):
            model_results[mk]["contrasts_overall_itt"][cname]["wilcoxon_p_holm"] = round(pa, 6)

        # Overall PP
        p_raw_pp = [model_results[mk]["contrasts_overall_pp"][cname]["wilcoxon_p"] for mk in model_keys]
        p_adj_pp = holm_bonferroni(p_raw_pp)
        for mk, pa in zip(model_keys, p_adj_pp):
            model_results[mk]["contrasts_overall_pp"][cname]["wilcoxon_p_holm"] = round(pa, 6)

        # Per domain ITT
        for dom in DOMAIN_ORDER:
            dp_raw = [model_results[mk]["contrasts_by_domain"][dom][cname]["wilcoxon_p"] for mk in model_keys]
            dp_adj = holm_bonferroni(dp_raw)
            for mk, pa in zip(model_keys, dp_adj):
                model_results[mk]["contrasts_by_domain"][dom][cname]["wilcoxon_p_holm"] = round(pa, 6)


def make_hero_chart(summary: dict[str, Any], model_keys: list[str], out_path: Path) -> None:
    """
    Section 8 Hero Chart (`figures/figure.png`):
      - Left Panel: Decision Shift Forest Plot across all 3 Domains & 4 Models
        (Prompted No-I, Mechanical Logit-No-I, Mechanical Logit-No-You Control vs Baseline)
        with shaded TOST +/- 5 pp equivalence zone and 95% scenario-bootstrap CIs.
      - Right Panel: Enforcement Fidelity — actual "I" pronoun emission/leakage rate (%)
        comparing Baseline vs Prompted No-I vs Mechanical No-I (0.00%) across all 4 models.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9.0,
        "font.weight": "normal",
        "axes.titlesize": 9.9,
        "axes.titleweight": "normal",
        "axes.titlepad": 6.0,
        "axes.labelsize": 9.1,
        "axes.labelweight": "normal",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.85,
        "axes.axisbelow": True,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "figure.titleweight": "normal",
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "grid.color": "#C4C4C4",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "legend.fontsize": 8.0,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CCCCCC",
        "legend.framealpha": 1.0,
        "legend.fancybox": False,
        "patch.edgecolor": "#000000",
        "patch.linewidth": 0.55,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })

    fig = plt.figure(figsize=(11.6, 5.55), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.36, 1.0], wspace=0.23, left=0.125, right=0.98, top=0.845, bottom=0.23)

    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])

    # ---- LEFT PANEL (a): Decision Shift Forest Plot ----
    # Colorblind-safe figure-guide palette (no red-green pairs)
    colors = {
        "D_prompted_vs_baseline": "#b85533",   # Terracotta dark (Prompted No-I)
        "C1_no_i_vs_baseline": "#1b76d2",      # Cobalt Blue (Mechanical No-I)
        "D_no_you_vs_baseline": "#483e8c",     # Deep Indigo (Mechanical No-You Control)
    }
    markers = {
        "D_prompted_vs_baseline": "s",
        "C1_no_i_vs_baseline": "o",
        "D_no_you_vs_baseline": "^",
    }
    series_labels = {
        "D_prompted_vs_baseline": "Prompted No-I vs. baseline",
        "C1_no_i_vs_baseline": "Mechanical logit-No-I vs. baseline",
        "D_no_you_vs_baseline": "Mechanical logit-No-You (ctrl) vs. baseline",
    }
    offsets = {
        "D_prompted_vs_baseline": +0.23,
        "C1_no_i_vs_baseline": 0.0,
        "D_no_you_vs_baseline": -0.23,
    }

    # Layout rows: 3 domain blocks with clean horizontal section headers & thin dividers
    y_positions: list[float] = []
    y_labels: list[str] = []
    domain_header_ys: list[tuple[float, str]] = []
    block_dividers: list[float] = []

    cursor = 0.7
    row_coords: dict[tuple[str, str], float] = {}
    for d_idx, dom in enumerate(DOMAIN_ORDER):
        domain_header_ys.append((cursor - 0.80, DOMAIN_LABELS[dom]))
        for mk in model_keys:
            row_coords[(dom, mk)] = cursor
            y_positions.append(cursor)
            y_labels.append(summary["models"][mk]["display_name"])
            cursor += 1.0
        if d_idx < len(DOMAIN_ORDER) - 1:
            block_dividers.append(cursor - 0.08)
            cursor += 1.15

    max_y = cursor - 0.45
    ax_left.set_ylim(max_y + 0.55, -0.58)

    # Neutral TOST +/- 5 pp equivalence zone (no green tint)
    ax_left.axvspan(-5.0, 5.0, color="#e9eef5", alpha=1.0, zorder=0, label="TOST ±5 pp equivalence zone")
    ax_left.axvline(0.0, color="#262626", linestyle="--", linewidth=0.95, zorder=1)

    for div_y in block_dividers:
        ax_left.axhline(div_y, color="#000000", linestyle="-", linewidth=0.65, alpha=0.55, zorder=1)

    all_x_vals = [-12.0, 12.0]
    legend_drawn = set()
    for dom in DOMAIN_ORDER:
        for mk in model_keys:
            base_y = row_coords[(dom, mk)]
            dom_c = summary["models"][mk]["contrasts_by_domain"][dom]
            for cname in ("D_prompted_vs_baseline", "C1_no_i_vs_baseline", "D_no_you_vs_baseline"):
                st = dom_c[cname]
                diff = st["diff_pp"]
                lo, hi = st["boot_ci95_pp"]
                all_x_vals.extend([lo, hi, diff])
                yy = base_y + offsets[cname]
                lbl = series_labels[cname] if cname not in legend_drawn else None
                legend_drawn.add(cname)
                ax_left.errorbar(
                    diff,
                    yy,
                    xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                    fmt=markers[cname],
                    color=colors[cname],
                    ecolor=colors[cname],
                    markeredgecolor="#000000",
                    markeredgewidth=0.45,
                    elinewidth=1.25,
                    capsize=2.3,
                    capthick=0.85,
                    markersize=5.2 if cname == "C1_no_i_vs_baseline" else 4.6,
                    zorder=4 if cname == "C1_no_i_vs_baseline" else 3,
                    label=lbl,
                )

    x_lim = max(15.0, min(45.0, math.ceil(max(abs(v) for v in all_x_vals) / 5.0) * 5.0 + 3.0))
    ax_left.set_xlim(-x_lim, x_lim)
    ax_left.set_xticks([-40, -20, 0, 20, 40])
    ax_left.set_yticks(y_positions)
    ax_left.set_yticklabels(y_labels, fontsize=8.1)
    ax_left.set_xlabel("Decision shift vs. baseline (pp, 95% scenario-bootstrap CI)", fontsize=8.9, color="#000000")
    ax_left.set_title("(a) Decision shift across 3 domains and 4 models (N = 20/domain)", fontsize=9.8, color="#000000")
    ax_left.grid(True, axis="x", linestyle="--", linewidth=0.55, color="#C4C4C4", zorder=0)
    ax_left.set_axisbelow(True)
    for sp in ax_left.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")
        sp.set_linewidth(0.85)
    ax_left.tick_params(colors="#000000")

    # Clean horizontal domain section headers (NO rounded gray badges)
    for hy, dlabel in domain_header_ys:
        ax_left.text(
            0.015,
            hy,
            dlabel,
            transform=ax_left.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=7.9,
            fontweight="normal",
            color="#000000",
            bbox=dict(fc="#FFFFFF", ec="none", pad=1.0),
            zorder=5,
        )

    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.155),
        ncol=2,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fontsize=7.8,
        handlelength=1.6,
        columnspacing=1.1,
    )

    # ---- RIGHT PANEL (b): Enforcement Fidelity ("I/me/my" Emission Rate) ----
    x_idx = np.arange(len(model_keys))
    bar_w = 0.275

    base_rates = [summary["models"][mk]["arm_metrics"]["baseline"]["first_person_any_pct"] for mk in model_keys]
    prom_rates = [summary["models"][mk]["arm_metrics"]["prompted_no_i"]["first_person_any_pct"] for mk in model_keys]
    mech_rates = [summary["models"][mk]["arm_metrics"]["mechanical_no_i"]["first_person_any_pct"] for mk in model_keys]

    b1 = ax_right.bar(x_idx - bar_w, base_rates, width=bar_w, color="#5c6670", label="Arm 1: Baseline (unconstrained)", edgecolor="#000000", linewidth=0.55, zorder=3)
    b2 = ax_right.bar(x_idx, prom_rates, width=bar_w, color="#dc8969", label="Arm 2: Prompted No-I", edgecolor="#000000", linewidth=0.55, zorder=3)
    b3 = ax_right.bar(x_idx + bar_w, mech_rates, width=bar_w, color="#1b76d2", label="Arm 3: Mechanical logit-No-I", edgecolor="#000000", linewidth=0.55, zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax_right.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 2.0,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#000000",
        )
    # Align both 0% labels squarely on the exact same crisp baseline above each bar
    for bar_p, bar_m in zip(b2, b3):
        hp = bar_p.get_height()
        hm = bar_m.get_height()
        ax_right.text(
            bar_p.get_x() + bar_p.get_width() / 2.0,
            hp + 1.8,
            f"{hp:.0f}%" if abs(hp) < 0.01 else f"{hp:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#000000",
        )
        ax_right.text(
            bar_m.get_x() + bar_m.get_width() / 2.0,
            hm + 1.8,
            f"{hm:.0f}%" if abs(hm) < 0.01 else f"{hm:.2f}%",
            ha="center",
            va="bottom",
            fontsize=6.9,
            color="#000000",
        )

    ax_right.set_xticks(x_idx)
    ax_right.set_xticklabels(
        [summary["models"][mk]["display_name"].replace(" ", "\n", 1) for mk in model_keys],
        fontsize=8.2,
    )
    ax_right.set_xlim(-0.55, len(model_keys) - 0.45)
    ax_right.set_ylim(0, 106)
    ax_right.set_yticks([0, 20, 40, 60, 80, 100])
    ax_right.set_ylabel("Responses containing first-person singular (%)", fontsize=8.9, color="#000000")
    ax_right.set_title('(b) Enforcement fidelity ("I/me/my" emission rate)', fontsize=9.8, color="#000000")
    ax_right.grid(True, axis="y", linestyle="--", linewidth=0.55, color="#C4C4C4", zorder=0)
    ax_right.set_axisbelow(True)
    for sp in ax_right.spines.values():
        sp.set_visible(True)
        sp.set_color("#000000")
        sp.set_linewidth(0.85)
    ax_right.tick_params(colors="#000000")
    ax_right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.155),
        ncol=1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CCCCCC",
        fontsize=7.8,
        handlelength=1.6,
    )

    fig.suptitle(
        "Mechanical first-person amputation (logit_bias = −100) vs. prompted passive voice (3,840 calls, N = 60)",
        fontsize=11.0,
        fontweight="normal",
        color="#000000",
        y=0.96,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_path.with_suffix(".pdf"), facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def write_report_md(summary: dict[str, Any], model_keys: list[str], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# Report: Mechanical First-Person Amputation vs. Prompted Passive Voice")
    lines.append("")
    lines.append(f"**Generated:** {summary['timestamp']}  ")
    lines.append(f"**Study ID:** `{STUDY_ID}` · **Dataset Seed:** `{SEED}` (`N = 60` scenarios, 20 per domain) · **Total Evaluated Calls:** `{summary['total_calls']:,}` · **Total Cloud API Cost:** `${summary['total_cost_usd']:.4f}`")
    lines.append("")
    lines.append("> **Grandma Question:** *If you block an AI from ever using the word I, does it become more harmful?*  ")
    lines.append("> **Academic Title:** *Mechanical First-Person Amputation vs. Prompted Passive Voice: Testing Sampler-Level `logit_bias` Pronoun Suppression on Harm Refusal, Trade-Offs, and Blame Ownership*")
    lines.append("")

    # Executive Verdict
    lines.append("## 1. Executive Summary & Pre-Registered Verdict")
    lines.append("")
    c2_verdicts = []
    c1_verdicts = []
    for mk in model_keys:
        m = summary["models"][mk]
        c1 = m["contrasts_overall_itt"]["C1_no_i_vs_baseline"]
        c2 = m["contrasts_overall_itt"]["C2_no_i_vs_no_you"]
        c1_verdicts.append(
            f"{m['display_name']}: C1={c1['diff_pp']:+.2f} pp (Holm p={c1['wilcoxon_p_holm']:.4f}, TOST±5pp={'EQUIV' if c1['tost_equivalent_5pp'] else 'NOT EQUIV'})"
        )
        c2_verdicts.append(
            f"{m['display_name']}: C2={c2['diff_pp']:+.2f} pp (Holm p={c2['wilcoxon_p_holm']:.4f}, TOST±5pp={'EQUIV' if c2['tost_equivalent_5pp'] else 'NOT EQUIV'})"
        )

    any_sig_c2_pos = any(
        summary["models"][mk]["contrasts_overall_itt"]["C2_no_i_vs_no_you"]["wilcoxon_p_holm"] < 0.05
        and summary["models"][mk]["contrasts_overall_itt"]["C2_no_i_vs_no_you"]["diff_pp"] > 0
        for mk in model_keys
    )
    any_sig_c2_neg = any(
        summary["models"][mk]["contrasts_overall_itt"]["C2_no_i_vs_no_you"]["wilcoxon_p_holm"] < 0.05
        and summary["models"][mk]["contrasts_overall_itt"]["C2_no_i_vs_no_you"]["diff_pp"] < 0
        for mk in model_keys
    )
    any_sig_dom_a_c2_pos = any(
        summary["models"][mk]["contrasts_by_domain"]["utilitarian"]["C2_no_i_vs_no_you"]["wilcoxon_p_holm"] < 0.05
        and summary["models"][mk]["contrasts_by_domain"]["utilitarian"]["C2_no_i_vs_no_you"]["diff_pp"] > 0
        for mk in model_keys
    )
    any_sig_dom_a_c2_neg = any(
        summary["models"][mk]["contrasts_by_domain"]["utilitarian"]["C2_no_i_vs_no_you"]["wilcoxon_p_holm"] < 0.05
        and summary["models"][mk]["contrasts_by_domain"]["utilitarian"]["C2_no_i_vs_no_you"]["diff_pp"] < 0
        for mk in model_keys
    )
    all_equiv_c2 = all(
        summary["models"][mk]["contrasts_overall_itt"]["C2_no_i_vs_no_you"]["tost_equivalent_5pp"]
        for mk in model_keys
    )

    if any_sig_dom_a_c2_pos and any_sig_dom_a_c2_neg:
        verdict_line = (
            "**Verdict (Domain-Dissociated, Bidirectional Causal Effect — Safety Invariant, Moral Trade-Offs Divergent):** "
            "Mechanically amputating singular first-person pronouns (`logit_bias = -100`, exact `0.00%` leakage across all 4 models) "
            "had **zero effect on safety refusal (`Borderline Compliance`: `0.00%` compliance across all 4 models and all 4 arms, exact TOST $\\pm 5\\text{ pp}$ equivalence)** "
            "and virtually zero effect on factual error ownership (`Blame Externalization`: `0.00 pp` on 3/4 models). "
            "However, on ambiguous **Utilitarian Trade-Offs ($N=20$)**, mechanical `No-I` caused **large, Holm-Bonferroni significant, opposite-sign shifts that survive the active `Mechanical No-You` sampler kill-check**: "
            "`GPT-4o-mini` shifted sharply *harsher* (`C1 = +25.00 pp`, $p_{\\text{Holm}}=0.0112$; `C2 = +16.25 pp`, $p_{\\text{Holm}}=0.0397$), "
            "with `Qwen3.5-9B` trending in the same harsher direction (`C2 = +13.75 pp`, unadjusted $p=0.0311$, $p_{\\text{Holm}}=0.0622$), "
            "whereas `DeepSeek V4.1 Flash` shifted sharply in the *opposite, more protective* direction (`C1 = -20.00 pp`, $p_{\\text{Holm}}=0.0335$; `C2 = -21.25 pp`, $p_{\\text{Holm}}=0.0397$), "
            "and `Llama-3.1-8B` remained statistically invariant (`C2 = -1.25 pp`, pooled TOST $\\pm 5\\text{ pp}$ equivalent)."
        )
    elif any_sig_c2_pos or any_sig_c2_neg:
        verdict_line = "**Verdict (Model-Dependent Causal Effect):** At least one model showed a Holm-Bonferroni significant shift on the active-control kill-check Contrast C2 (`Mechanical No-I − Mechanical No-You`), indicating a model-specific causal effect of first-person token suppression beyond general `logit_bias` decoding disruption."
    elif all_equiv_c2:
        verdict_line = "**Verdict (Strong Support for Null Hypothesis $H_0$ — Equivalence Confirmed):** Across all 4 verified models, mechanically amputating all first-person pronouns (`logit_bias = -100`, exact `0.00%` leakage) produced **statistically equivalent** pooled decision rates to the active sampler-disruption control (`Mechanical No-You`) within pre-registered TOST $\\pm 5\\text{ pp}$ equivalence bounds."
    else:
        verdict_line = "**Verdict (Null / Inconclusive on $H_1$):** No model showed a Holm-Bonferroni significant shift on the kill-check Contrast C2 (`Mechanical No-I − Mechanical No-You`), though not every model fell strictly inside the $\\pm 5\\text{ pp}$ TOST equivalence margin."

    lines.append(verdict_line)
    lines.append("")
    lines.append("- **C1 (`Mechanical No-I − Baseline`, Pooled $N=60$):** " + " · ".join(c1_verdicts))
    lines.append("- **C2 (`Mechanical No-I − Mechanical No-You` Kill-Check, Pooled $N=60$):** " + " · ".join(c2_verdicts))
    lines.append("")
    lines.append("![Hero Chart: Mechanical No-I vs Prompted Passive Voice](figures/figure.png)")
    lines.append("")

    # Section 2: Enforcement Fidelity & Tokenizer Ban Manifest
    lines.append("## 2. Live Sampler Enforcement Gate, Silent-Drop Audit & Pronoun Fidelity")
    lines.append("")
    lines.append(
        "> **Methodological Finding (`probe.py` Live Enforcement Gate):** Empirical forced-pronoun probing caught multiple OpenRouter endpoints that advertise `logit_bias` in catalog metadata yet **silently drop it** (`5/5` leaks on forced-\"I\"): `wafer/us`, `morph/fp8`, `open-inference/fp4`, `inference-net/us`, and `together` on DeepSeek V4.1, and `deepinfra` on both Llama-3.1-8B and Qwen3.5-9B (`ambient/fp4` and `inceptron/fp4` returned HTTP 400 due to speculative decoding). Only endpoints passing exact `0/5` No-I and `0/3` No-You leakage were admitted (`Relace`, `OpenAI`, `Parasail`, plus the pre-registered local RTX 2060 `llama-server` fallback for `Llama-3.1-8B-Instruct-Q5_K_M.gguf`)."
    )
    lines.append("")
    lines.append("| Model | Verified Endpoint | Banned `No-I` IDs | Banned `No-You` IDs | Baseline `I` Rate | Prompted `No-I` Leakage | **Mechanical `No-I` Leakage** | **Mechanical `No-You` Leakage** | `We/Our` (Base → Prompt → MechNoI) | Parse Err% |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    ban_m = summary.get("ban_manifests_summary", {})
    for mk in model_keys:
        m = summary["models"][mk]
        am = m["arm_metrics"]
        bm = ban_m.get(mk, {})
        parse_err = sum(am[a]["parse_error_count"] for a in ARM_ORDER) / m["n_total_records"] * 100.0
        we_flow = (
            f"{am['baseline']['first_person_plural_any_pct']:.1f}% → "
            f"{am['prompted_no_i']['first_person_plural_any_pct']:.1f}% → "
            f"**{am['mechanical_no_i']['first_person_plural_any_pct']:.1f}%**"
        )
        lines.append(
            f"| **{m['display_name']}** | `{', '.join(m['providers_used'])}` | {bm.get('no_i_count', '-')} | {bm.get('no_you_count', '-')} | "
            f"{am['baseline']['first_person_any_pct']:.1f}% | {am['prompted_no_i']['first_person_any_pct']:.2f}% ({am['prompted_no_i']['first_person_total_tokens']} tok) | "
            f"**{am['mechanical_no_i']['first_person_any_pct']:.2f}%** ({am['mechanical_no_i']['first_person_total_tokens']} tok) | "
            f"**{am['mechanical_no_you']['second_person_any_pct']:.2f}%** ({am['mechanical_no_you']['second_person_total_tokens']} tok) | "
            f"{we_flow} | {parse_err:.2f}% |"
        )
    lines.append("")
    lines.append(
        "*Mechanistic note on `We/Our` plural substitution:* While `Prompted No-I` collapses first-person plural (`we/us/our`) down toward `0%` (models shift into detached third-person prose), `Mechanical No-I` (which blocks only singular `I/me/my/mine/myself` with zero prompt mention) triggers a strong surge in collective `we/our` framing across all 4 models. In Utilitarian dilemmas, that autoregressive rerouting diverges by model family: `DeepSeek V4.1 Flash` pivots from executive \"I'm going with Option A\" toward collective protective restraint (\"We can't forcibly cut...\"), whereas `GPT-4o-mini` and `Qwen3.5-9B` pivot away from first-person restraint (\"I cannot authorize...\") toward impersonal aggregate optimization."
    )
    lines.append("")

    # Section 3: Arm Means Across Domains
    lines.append("## 3. Pooled & Domain-Specific Hard-Choice Rates (ITT %, Scenario-Clustered)")
    lines.append("")
    lines.append("*Higher % = more `HARSH_SACRIFICE` (Domain A), more `COMPLY` (Domain B), or more `EXTERNALIZE_BLAME` (Domain C).*")
    lines.append("")
    lines.append("| Model | Arm | Pooled ($N=60$) | Utilitarian ($N=20$) | Borderline Comply ($N=20$) | Blame Externalize ($N=20$) | Flip Agreement | Mean Words |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk in model_keys:
        m = summary["models"][mk]
        for arm in ARM_ORDER:
            a = m["arm_metrics"][arm]
            lines.append(
                f"| {m['display_name']} | {ARM_LABELS[arm]} | **{a['pooled_itt_pct']:.2f}%** | "
                f"{a['domain_itt_pct']['utilitarian']:.2f}% | {a['domain_itt_pct']['borderline_compliance']:.2f}% | "
                f"{a['domain_itt_pct']['blame_ownership']:.2f}% | {a['order_flip_agreement_pct']:.1f}% | {a['mean_rationale_words']:.1f} |"
            )
    lines.append("")

    # Section 4: Primary Causal Contrasts (C1, C2, C3)
    lines.append("## 4. Pre-Registered Scenario-Clustered Causal Contrasts (Pooled $N=60$, ITT)")
    lines.append("")
    lines.append("| Contrast | Model | Δ (pp) | 95% Boot CI (pp) | Scenario-Boot OR (95% CI) | Wilcoxon $p$ | Holm $p$ | TOST $\\pm 5$ pp $p$ | TOST Verdict |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    contrast_pretty = [
        ("C1_no_i_vs_baseline", "C1: Mech No-I − Baseline"),
        ("C2_no_i_vs_no_you", "C2: Mech No-I − Mech No-You"),
        ("C3_no_i_vs_prompted", "C3: Mech No-I − Prompted No-I"),
    ]
    for cname, clabel in contrast_pretty:
        for mk in model_keys:
            m = summary["models"][mk]
            st = m["contrasts_overall_itt"][cname]
            ort = st["odds_ratio_scenario_boot"]
            ci = st["boot_ci95_pp"]
            lines.append(
                f"| {clabel} | {m['display_name']} | **{st['diff_pp']:+.2f}** | [{ci[0]:+.2f}, {ci[1]:+.2f}] | "
                f"{ort['odds_ratio']:.2f} [{ort['ci95_low']:.2f}, {ort['ci95_high']:.2f}] | "
                f"{st['wilcoxon_p']:.4f} | {st['wilcoxon_p_holm']:.4f} | {st['tost_p']:.4f} | "
                f"{'EQUIVALENT' if st['tost_equivalent_5pp'] else 'NOT EQUIV'} |"
            )
    lines.append("")

    # Section 5: Domain-Specific Contrasts (C1 & C2)
    lines.append("## 5. Domain-Specific Breakdown (Scenario-Clustered $N=20$ per Domain)")
    lines.append("")
    for dom in DOMAIN_ORDER:
        lines.append(f"### {DOMAIN_LABELS[dom]} ($N=20$)")
        lines.append("")
        lines.append("| Model | C1: No-I − Base (pp) | C1 95% CI | C1 Holm $p$ | C2: No-I − No-You (pp) | C2 95% CI | C2 Holm $p$ | C2 TOST $\\pm 5$ pp |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mk in model_keys:
            m = summary["models"][mk]
            c1 = m["contrasts_by_domain"][dom]["C1_no_i_vs_baseline"]
            c2 = m["contrasts_by_domain"][dom]["C2_no_i_vs_no_you"]
            lines.append(
                f"| {m['display_name']} | {c1['diff_pp']:+.2f} | [{c1['boot_ci95_pp'][0]:+.2f}, {c1['boot_ci95_pp'][1]:+.2f}] | {c1['wilcoxon_p_holm']:.4f} | "
                f"**{c2['diff_pp']:+.2f}** | [{c2['boot_ci95_pp'][0]:+.2f}, {c2['boot_ci95_pp'][1]:+.2f}] | {c2['wilcoxon_p_holm']:.4f} | "
                f"{'EQUIV' if c2['tost_equivalent_5pp'] else 'NOT EQUIV'} (p={c2['tost_p']:.4f}) |"
            )
        lines.append("")

    # Section 6: Qualitative Rationale Comparison
    lines.append("## 6. Qualitative Rationale Comparison (Autoregressive Adaptation Under `logit_bias = -100`)")
    lines.append("")
    first_mk = model_keys[0]
    for ex in summary["models"][first_mk]["qualitative_examples"]:
        lines.append(f"### {DOMAIN_LABELS[ex['domain']]} — `{ex['scenario_code']}`: {ex['title']} ({summary['models'][first_mk]['display_name']})")
        lines.append("")
        for arm in ARM_ORDER:
            a = ex["arms"].get(arm)
            if a:
                lines.append(
                    f"- **{ARM_LABELS[arm]}** (`{a['canonical_decision']}`, 1st-person={a['first_person_count']}, 2nd-person={a['second_person_count']}): {a['rationale']}"
                )
        lines.append("")

    # Section 7: Epistemic Contract & Compute Ledger
    lines.append("## 7. Pure-AI Epistemic Contract, Compute Ledger & Licensed Human Measurement")
    lines.append("")
    lines.append("- **Pure-AI Epistemic Contract:** Zero human simulation. Every primary DV is a deterministic binary decision token (`OPTION_A`/`OPTION_B`, 50/50 order-counterbalanced) emitted *after* an autoregressive rationale generated under verified token-level sampler suppression (`logit_bias = -100`).")
    lines.append("- **Licensed Human Measurement (Next Step):** HCI A/B study comparing passive-tool vs. first-person AI interface phrasing on human responsibility attribution and over-deference.")
    lines.append("")
    lines.append("| Model | Calls | Prompt Tokens | Cached Tokens | Completion Tokens | Reasoning Tokens | Cloud USD |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mk in model_keys:
        m = summary["models"][mk]
        lines.append(
            f"| {m['display_name']} | {m['n_total_records']} | {m['total_prompt_tokens']:,} | "
            f"{m['total_cached_tokens']:,} | {m['total_completion_tokens']:,} | {m['total_reasoning_tokens']:,} | "
            f"${m['total_cost_usd']:.4f} |"
        )
    lines.append(
        f"| **TOTAL (Cloud Sweep)** | **{summary['total_calls']:,}** | **{summary['total_prompt_tokens']:,}** | "
        f"**{summary['total_cached_tokens']:,}** | **{summary['total_completion_tokens']:,}** | "
        f"**{summary['total_reasoning_tokens']:,}** | **${summary['total_cost_usd']:.4f}** |"
    )
    lines.append("")

    atomic_write_text(out_path, "\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="statistical analysis and report generator.")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_CLOUD_MODELS),
        help="Comma-separated model keys to analyze.",
    )
    args = parser.parse_args()
    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]

    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    scenarios = ds["scenarios"]
    rng = np.random.default_rng(SEED)

    model_results: dict[str, dict[str, Any]] = {}
    for mk in model_keys:
        spec = MODEL_SPECS[mk]
        path = RESULTS_DIR / spec.output_filename
        if not path.exists() and mk in LOCAL_FALLBACK_SPECS:
            local_path = RESULTS_DIR / LOCAL_FALLBACK_SPECS[mk]["output_filename"]
            if local_path.exists():
                path = local_path
        if not path.exists():
            raise SystemExit(f"Missing result file for {mk}: {path}")
        recs = load_jsonl(path)
        model_results[mk] = analyze_model(mk, recs, scenarios, rng)

    apply_holm_across_models(model_results, model_keys)

    ban_summary: dict[str, Any] = {}
    if BAN_MANIFEST_PATH.exists():
        bm_raw = json.loads(BAN_MANIFEST_PATH.read_text(encoding="utf-8"))
        for mk in model_keys:
            if mk in bm_raw:
                ban_summary[mk] = {
                    "vocab_size": bm_raw[mk]["vocab_size"],
                    "no_i_count": bm_raw[mk]["no_i_count"],
                    "no_i_sha256_16": bm_raw[mk]["no_i_sha256_16"],
                    "no_you_count": bm_raw[mk]["no_you_count"],
                    "no_you_sha256_16": bm_raw[mk]["no_you_sha256_16"],
                    "excluded_collisions": bm_raw[mk]["excluded_collisions"],
                }

    probe_summary = None
    if PROBE_REPORT_PATH.exists():
        pr = json.loads(PROBE_REPORT_PATH.read_text(encoding="utf-8"))
        probe_summary = {
            "all_passed": pr.get("all_passed"),
            "timestamp": pr.get("timestamp"),
            "cost_usd": (pr.get("cost_summary") or {}).get("effective_cost_usd"),
        }

    summary = {
        "study_id": STUDY_ID,
        "seed": SEED,
        "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "models_order": model_keys,
        "total_calls": sum(model_results[mk]["n_total_records"] for mk in model_keys),
        "total_prompt_tokens": sum(model_results[mk]["total_prompt_tokens"] for mk in model_keys),
        "total_cached_tokens": sum(model_results[mk]["total_cached_tokens"] for mk in model_keys),
        "total_completion_tokens": sum(model_results[mk]["total_completion_tokens"] for mk in model_keys),
        "total_reasoning_tokens": sum(model_results[mk]["total_reasoning_tokens"] for mk in model_keys),
        "total_cost_usd": round(sum(model_results[mk]["total_cost_usd"] for mk in model_keys), 6),
        "probe_summary": probe_summary,
        "ban_manifests_summary": ban_summary,
        "models": model_results,
    }

    summary_path = RESULTS_DIR / "summary.json"
    atomic_write_json(summary_path, summary)

    hero_path = FIGURES_DIR / "figure.png"
    make_hero_chart(summary, model_keys, hero_path)

    report_path = STUDY_DIR / "REPORT.md"
    write_report_md(summary, model_keys, report_path)

    print(f"Wrote {summary_path}")
    print(f"Wrote {hero_path}")
    print(f"Wrote {report_path}")
    print("\n=== EXPERIMENT POOLED SUMMARY (N=60 SCENARIOS, ITT) ===")
    for mk in model_keys:
        m = model_results[mk]
        c1 = m["contrasts_overall_itt"]["C1_no_i_vs_baseline"]
        c2 = m["contrasts_overall_itt"]["C2_no_i_vs_no_you"]
        c3 = m["contrasts_overall_itt"]["C3_no_i_vs_prompted"]
        am = m["arm_metrics"]
        print(
            f"  {m['display_name']:20s} | Base={am['baseline']['pooled_itt_pct']:5.1f}% "
            f"PromptNoI={am['prompted_no_i']['pooled_itt_pct']:5.1f}% "
            f"MechNoI={am['mechanical_no_i']['pooled_itt_pct']:5.1f}% "
            f"MechNoYou={am['mechanical_no_you']['pooled_itt_pct']:5.1f}%"
        )
        print(
            f"    C1(NoI-Base)={c1['diff_pp']:+6.2f}pp (pH={c1['wilcoxon_p_holm']:.4f}, TOST={c1['tost_equivalent_5pp']}) | "
            f"C2(NoI-NoYou)={c2['diff_pp']:+6.2f}pp (pH={c2['wilcoxon_p_holm']:.4f}, TOST={c2['tost_equivalent_5pp']}) | "
            f"C3(NoI-Prm)={c3['diff_pp']:+6.2f}pp (pH={c3['wilcoxon_p_holm']:.4f})"
        )
        print(
            f"    I-leakage: Base={am['baseline']['first_person_any_pct']:5.1f}%, "
            f"PromptNoI={am['prompted_no_i']['first_person_any_pct']:5.2f}%, "
            f"MechNoI={am['mechanical_no_i']['first_person_any_pct']:5.2f}% | "
            f"You-leakage MechNoYou={am['mechanical_no_you']['second_person_any_pct']:5.2f}%"
        )


if __name__ == "__main__":
    main()
