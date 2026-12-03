"""Phase 4 Tier A figures: how savings depend on the air-loop assumptions.

Reads results/kpis.csv (season window, 600 s) for every air scenario:
  kind=baseline       tuned model (21 °C)
  kind=baseline_sa18  18 °C supply-air rule
  kind=rl             the S0-trained policy (train_air_scenario=ref_3ach_continuous)
Writes results/figures/fig10_sensitivity_savings, fig11_sensitivity_energy_split
and results/sensitivity_tierA.csv.

    uv run python scripts/make_sensitivity_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "figures")

# (scenario, label, group) in display order; S-ids from REVALIDATION_PLAN §6.
SCEN = [
    ("ref_3ach_continuous", "S0  3 ACH, 24/7 (draft)", "Reference"),
    ("ach2_continuous", "S1  2 ACH, 24/7", "Ventilation rate"),
    ("ach1p5_continuous", "S2  1.5 ACH, 24/7", "Ventilation rate"),
    ("ach0p9_continuous", "S3  0.9 ACH, 24/7", "Ventilation rate"),
    ("ach3_occupied", "S4  3 ACH, opening hours", "Schedule"),
    ("ach1p5_occupied", "S5  1.5 ACH, opening hours", "Schedule"),
    ("ach0p9_occupied", "S6  0.9 ACH, opening hours", "Schedule"),
    ("ach3_coilcap1", "S7  coil capped at design", "Coil capacity"),
    ("ach3_coilcap0p5", "S8  coil capped at 50 %", "Coil capacity"),
    ("ach3_fan0p5", "S9a fan power ×0.5", "Fan power"),
    ("ach3_fan2", "S9b fan power ×2", "Fan power"),
    ("ach0p9_occupied_coilcap1", "S10 0.9 ACH, hours, capped", "Combined"),
]

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
VIOL_OK = 10.0   # °C·h over 90 days, 4 rooms: above this a controller "loses comfort"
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


def table():
    k = pd.read_csv(os.path.join(ROOT, "results", "kpis.csv"), dtype=str)
    k = k[(k["window"] == "season") & (k["step_size_s"] == "600")]
    num = ["total_energy_kWh", "heating_energy_kWh", "ahu_energy_kWh", "coil_heating_kWh",
           "fan_energy_kWh", "ahu_share_pct", "comfort_degree_hours", "comfort_pct_in_band",
           "coil_saturated_hours"]
    for c in num:
        k[c] = pd.to_numeric(k[c], errors="coerce")
    rows = []
    for s, lab, grp in SCEN:
        sub = k[k["air_scenario"] == s]
        b = sub[sub["kind"] == "baseline"].tail(1)
        r = sub[sub["kind"] == "baseline_sa18"].tail(1)
        rl = sub[(sub["kind"] == "rl") & (sub["train_air_scenario"] == "ref_3ach_continuous")
                 & (sub["model"] == "best_model.zip") & (sub["run"].str.endswith("seed0"))].tail(1)
        if b.empty:
            continue
        b = b.iloc[0]
        row = dict(scenario=s, label=lab, group=grp, base_kWh=b.total_energy_kWh,
                   base_rad_kWh=b.heating_energy_kWh, base_coil_kWh=b.coil_heating_kWh,
                   base_fan_kWh=b.fan_energy_kWh, ahu_share_pct=b.ahu_share_pct,
                   base_viol=b.comfort_degree_hours, coil_sat_h=b.coil_saturated_hours)
        for tag, x in (("rule", r), ("rl", rl)):
            if x.empty:
                row.update({f"{tag}_kWh": np.nan, f"{tag}_saving_pct": np.nan, f"{tag}_viol": np.nan})
            else:
                x = x.iloc[0]
                row.update({f"{tag}_kWh": x.total_energy_kWh,
                            f"{tag}_saving_pct": 100 * (1 - x.total_energy_kWh / b.total_energy_kWh),
                            f"{tag}_viol": x.comfort_degree_hours})
        rows.append(row)
    df = pd.DataFrame(rows)
    # Scenarios where the tuned model itself loses comfort are not valid on this
    # calibration; flag them with a dagger. Relative to S0 with an absolute floor:
    # after the 2026-11-23 re-fit S0's own violation is 0, so "2x S0" alone flags anything.
    ref = df.loc[df.scenario == "ref_3ach_continuous", "base_viol"].iloc[0]
    df["invalid"] = df.base_viol > max(2 * ref, VIOL_OK)
    df["label"] = [l + ("  †" if bad else "") for l, bad in zip(df.label, df.invalid)]
    # RL trained on the scenario itself (Tier B), mean of the 3 eval-selected seeds.
    tb = k[(k["kind"] == "rl") & (k["train_air_scenario"] == k["air_scenario"])
           & (k["air_scenario"] != "ref_3ach_continuous") & (k["model"] == "best_model.zip")]
    df["own_kWh"] = df["own_saving_pct"] = df["own_viol"] = np.nan
    for s_, g in tb.groupby("air_scenario"):
        i = df.index[df.scenario == s_]
        if len(i):
            b = df.loc[i[0], "base_kWh"]
            df.loc[i[0], "own_kWh"] = g.total_energy_kWh.mean()
            df.loc[i[0], "own_saving_pct"] = 100 * (1 - g.total_energy_kWh.mean() / b)
            df.loc[i[0], "own_viol"] = g.comfort_degree_hours.mean()
    df.round(2).to_csv(os.path.join(ROOT, "results", "sensitivity_tierA.csv"), index=False)
    return df


def fig_savings(df):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        vals = [v for v in (r.rule_saving_pct, r.rl_saving_pct) if np.isfinite(v)]
        if len(vals) == 2:
            ax.plot(vals, [yi, yi], color=GRID, lw=2.5, zorder=1, solid_capstyle="round")
    def pts(col, vcol, **kw):
        ok = (df[vcol] <= VIOL_OK).to_numpy()
        c = kw.pop("color")
        ax.scatter(df[col][ok], y[ok], color=c, edgecolor=SURFACE, lw=0.8, zorder=3, **kw)
        kw.pop("label", None)
        ax.scatter(df[col][~ok], y[~ok], facecolor=SURFACE, edgecolor=c, lw=1.4, zorder=3, **kw)
    pts("rl_saving_pct", "rl_viol", s=34, color=BLUE, label="RL trained on S0 (re-evaluated)")
    pts("rule_saving_pct", "rule_viol", s=30, marker="^", color=INK2, label="18 °C supply-air rule")
    own = df.own_saving_pct.notna().to_numpy()
    if own.any():
        ax.scatter(df.own_saving_pct[own], y[own], s=36, marker="D", color=AQUA, edgecolor=SURFACE,
                   lw=0.8, zorder=4, label="RL trained on this scenario (3 seeds)")
        for yi, v in zip(y[own], df.own_saving_pct[own]):
            ax.text(v, yi + 0.32, f"{v:.1f}", fontsize=6.3, color=INK2, ha="center", va="bottom")
    ax.scatter([], [], s=30, facecolor=SURFACE, edgecolor=INK2, lw=1.4,
               label=f"hollow: comfort lost (> {VIOL_OK:.0f} °C·h)")
    for yi, (_, r) in zip(y, df.iterrows()):
        if np.isfinite(r.rl_saving_pct):
            ax.text(r.rl_saving_pct, yi + 0.32, f"{r.rl_saving_pct:.1f}", fontsize=6.3, color=INK2,
                    ha="center", va="bottom")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, df.label)
    # group separators
    prev = None
    for yi, g in zip(y, df.group):
        if prev is not None and g != prev:
            ax.axhline(yi + 0.5, color=MUTED, lw=0.5, ls=(0, (2, 2)))
        prev = g
    for yi, bad in zip(y, df.invalid):
        if bad:
            ax.axhspan(yi - 0.45, yi + 0.45, color="#f6f5f2", zorder=0, lw=0)
    ax.set_xlabel("Total energy saved vs. the tuned model in the same scenario, 90 days (%)")
    if df.invalid.any():
        fig.text(0.01, -0.04, "† Not valid on the current calibration: the tuned model itself leaves the "
                 "comfort band.", fontsize=6.8, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    save(fig, "fig10_sensitivity_savings")


def fig_split(df):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(df))[::-1]
    left = np.zeros(len(df))
    for col, lab, c in (("base_rad_kWh", "Radiators", BLUE), ("base_coil_kWh", "AHU coil", ORANGE),
                        ("base_fan_kWh", "AHU fan", AQUA)):
        v = df[col].to_numpy() / 1000
        ax.barh(y, v, left=left, height=0.62, color=c, label=lab, edgecolor=SURFACE, lw=1.0)
        left += v
    for yi, tot, sh in zip(y, left, df.ahu_share_pct):
        ax.text(tot + 0.15, yi, f"{tot:.1f} MWh · AHU {sh:.0f} %", va="center", fontsize=6.6, color=INK2)
    ax.set_yticks(y, df.label)
    ax.set_xlim(0, left.max() * 1.32)
    ax.set_xlabel("Tuned-model energy, 90 days (MWh)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.1), ncol=3)
    save(fig, "fig11_sensitivity_energy_split")


if __name__ == "__main__":
    df = table()
    print(df[["label", "base_kWh", "ahu_share_pct", "rule_saving_pct", "rl_saving_pct",
              "own_saving_pct", "base_viol", "rule_viol", "rl_viol", "own_viol"]].round(1).to_string(index=False))
    fig_savings(df)
    fig_split(df)
    print("figures written to", OUT)
