"""Paper-ready figures for Phase 2 (re-calibration) and Phase 3 (reference RL policy).

Reads only committed / run outputs:
  results/rl/hydronic/ref_3ach_continuous/seed*/compare_ref_3ach_continuous_600s.json
  use_case/logs/hydronic/ref_3ach_continuous/seed*/evaluations.npz
Writes PDF (vector, for the paper) + PNG (300 dpi) to results/figures/.

    uv run python scripts/make_phase3_figures.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results", "rl", "hydronic", "ref_3ach_continuous")
LOGS = os.path.join(ROOT, "use_case", "logs", "hydronic", "ref_3ach_continuous")
OUT = os.path.join(ROOT, "results", "figures")
SEEDS = [0, 1, 2]
WINDOWS = [("dec_4d", "4 days (Dec)"), ("dec_30d", "30 days (Dec)"), ("season", "90 days (Dec–Feb)")]
WLAB2 = ["4 days\n(Dec)", "30 days\n(Dec)", "90 days\n(Dec–Feb)"]
MODELS = [("best_model.zip", "eval-selected"), ("ppo_skoven.zip", "terminal")]
DRAFT_SAVINGS = {"dec_30d": 19.7, "season": 12.9}   # conference draft, Table 2

# Validated categorical slots 1-3 (dataviz reference palette, light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_compare():
    out = {}
    for s in SEEDS:
        with open(os.path.join(RES, f"seed{s}", "compare_ref_3ach_continuous_600s.json")) as f:
            out[s] = json.load(f)["results"]
    return out


def load_rule(kind="baseline_sa18"):
    """Latest KPI row per window for a rule-based controller from results/kpis.csv."""
    import csv
    rows = {}
    with open(os.path.join(ROOT, "results", "kpis.csv")) as f:
        for r in csv.DictReader(f):
            if (r["kind"] == kind and r["air_scenario"] == "ref_3ach_continuous"
                    and r["step_size_s"] == "600"):
                rows[r["window"]] = {k: float(v) for k, v in r.items()
                                     if k.endswith(("_kWh", "_hours", "_pct", "_C", "_target", "_band"))
                                     and v not in ("", None)}
    return rows


def savings(b, r):
    return 100.0 * (b["total_energy_kWh"] - r["total_energy_kWh"]) / b["total_energy_kWh"]


# --- Fig 1: calibration accuracy, draft vs re-run --------------------------------
def fig_calibration():
    signals = ["Room A", "Room B", "Room C", "Room D", "Supply water", "Return water"]
    draft = [2.39, 2.45, 2.87, 5.80, 26.9, 43.5]
    rerun = [2.53, 3.63, 2.54, 5.45, 9.08, 6.14]   # 2026-11-23 re-fit (8-week envelope)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    y = np.arange(len(signals))
    h = 0.36
    for off, vals, col, lab in [(-h / 2 - 0.01, draft, MUTED, "Draft (UA bug)"),
                                (h / 2 + 0.01, rerun, BLUE, "Re-calibrated")]:
        ax.barh(y + off, vals, height=h, color=col, label=lab)
        for yi, v in zip(y + off, vals):
            ax.text(v + 0.6, yi, f"{v:.1f}", va="center", fontsize=6.5, color=INK2)
    ax.axvline(30, color=INK2, lw=0.8, ls=(0, (3, 2)))
    ax.text(30.6, -0.75, "ASHRAE 14 hourly\nlimit (30 %)", fontsize=6.5, color=INK2, va="top")
    ax.set_yticks(y, signals)
    ax.invert_yaxis()
    ax.set_xlabel("CV-RMSE (%)")
    ax.set_xlim(0, 50)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center right")
    ax.set_title("Digital-twin validation, Mar–Apr 2025", loc="left")
    save(fig, "fig1_calibration_cvrmse")


# --- Fig 2: energy breakdown baseline vs RL per window ----------------------------
def fig_energy(cmp, rule):
    r0 = cmp[0]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    comps = [("heating_energy_kWh", "Radiators", BLUE), ("coil_heating_kWh", "AHU coil", ORANGE),
             ("fan_energy_kWh", "AHU fan", AQUA)]
    for ax, (w, wlab) in zip(axes, WINDOWS):
        b = r0[f"{w}|best_model.zip"]["baseline"]
        rl_all = [cmp[s][f"{w}|best_model.zip"]["rl"] for s in SEEDS]
        rl = {k: float(np.mean([r[k] for r in rl_all])) for k in rl_all[0]}
        x = np.array([0, 1, 2])
        bottom = np.zeros(3)
        for key, lab, col in comps:
            vals = np.array([b[key], rule[w][key], rl[key]])
            ax.bar(x, vals, bottom=bottom, width=0.6, color=col, label=lab,
                   edgecolor=SURFACE, linewidth=1.0)
            bottom += vals
        top = bottom.max()
        sv = [None, savings(b, rule[w]), np.mean([savings(b, r) for r in rl_all])]
        for xi, tot, v in zip(x, bottom, sv):
            lab = f"{tot:,.0f}" if v is None else f"{tot:,.0f}\n−{v:.1f} %"
            ax.text(xi, tot + 0.02 * top, lab, ha="center", va="bottom", fontsize=6.8,
                    linespacing=1.1)
        ax.set_ylim(0, top * 1.22)
        ax.set_xticks(x, ["Baseline\n21 °C", "Rule\n18 °C", "RL\n(PPO)"])
        ax.set_title(wlab, loc="left")
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].set_ylabel("Energy (kWh)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig2_energy_breakdown")


# --- Fig 3: savings per window, seeds x checkpoints, vs draft --------------------
def fig_savings(cmp, rule):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    markers = {"best_model.zip": "o", "ppo_skoven.zip": "D"}
    for i, (w, wlab) in enumerate(WINDOWS):
        for j, (m, mlab) in enumerate(MODELS):
            vals = [savings(cmp[s][f"{w}|{m}"]["baseline"], cmp[s][f"{w}|{m}"]["rl"]) for s in SEEDS]
            xs = i - 0.24 + j * 0.24 + np.array([-0.04, 0, 0.04])
            ax.scatter(xs, vals, s=22, marker=markers[m], color=BLUE if j == 0 else ORANGE,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3,
                       label=f"RL, {mlab} (3 seeds)" if i == 0 else None)
        rb = cmp[0][f"{w}|best_model.zip"]["baseline"]
        ax.scatter([i + 0.24], [savings(rb, rule[w])], s=30, marker="^", color=INK2,
                   edgecolor=SURFACE, linewidth=0.8, zorder=3,
                   label="Rule: supply air fixed at 18 °C" if i == 0 else None)
        if w in DRAFT_SAVINGS:
            ax.hlines(DRAFT_SAVINGS[w], i - 0.32, i + 0.32, color=INK2, lw=1.2, ls=(0, (3, 2)),
                      label="Draft paper" if w == "dec_30d" else None, zorder=2)
        mean = np.mean([savings(cmp[s][f"{w}|best_model.zip"]["baseline"],
                                cmp[s][f"{w}|best_model.zip"]["rl"]) for s in SEEDS])
    ax.set_xticks(range(3), WLAB2)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0, 50)
    ax.set_ylabel("Total energy saved vs. baseline (%)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.8)
    ax.set_title("Savings by evaluation window", loc="left")
    save(fig, "fig3_savings_by_window")


# --- Fig 4: training convergence ----------------------------------------------
def fig_training():
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for s, col in zip(SEEDS, [BLUE, ORANGE, AQUA]):
        d = np.load(os.path.join(LOGS, f"seed{s}", "evaluations.npz"))
        t, r = d["timesteps"] / 1e3, d["results"][:, 0]
        ax.plot(t, r, color=col, lw=2, marker="o", ms=3.5, label=f"Seed {s}")
    ax.set_xlabel("Training steps (×1000)")
    ax.set_ylabel("Episode reward, 90-day eval")
    ax.set_xlim(0, 520)
    ax.legend(loc="lower right")
    ax.set_title("PPO convergence on held-out season", loc="left")
    save(fig, "fig4_training_convergence")


# --- Fig 5: comfort over the season ---------------------------------------------
def fig_comfort(cmp, rule):
    b = cmp[0]["season|best_model.zip"]["baseline"]
    rls = [cmp[s]["season|best_model.zip"]["rl"] for s in SEEDS]
    vals = [b["comfort_degree_hours"], rule["season"]["comfort_degree_hours"],
            np.mean([r["comfort_degree_hours"] for r in rls])]
    band = [b["comfort_pct_in_band"], rule["season"]["comfort_pct_in_band"],
            np.mean([r["comfort_pct_in_band"] for r in rls])]
    fig, ax = plt.subplots(figsize=(3.5, 1.7))
    ax.barh([0, 1, 2], vals, height=0.55, color=[MUTED, INK2, BLUE])
    for yi, (v, p) in enumerate(zip(vals, band)):
        ax.text(v + 0.02 * max(vals), yi, f"{v:.1f} °C·h  ({p:.1f} % in band)", va="center", fontsize=7)
    ax.set_yticks([0, 1, 2], ["Baseline 21 °C", "Rule 18 °C", "RL (PPO)"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.9)
    ax.set_xlabel("Comfort-band violation, 90 days (°C·h)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Comfort, Dec–Feb (sum over 4 rooms)", loc="left")
    save(fig, "fig5_comfort_season")


if __name__ == "__main__":
    cmp = load_compare()
    fig_calibration()
    rule = load_rule()
    fig_energy(cmp, rule)
    fig_savings(cmp, rule)
    fig_training()
    fig_comfort(cmp, rule)
    print("figures written to", OUT)
