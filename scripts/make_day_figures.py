"""Day-level and season-trend figures: RL policy vs the tuned rule-based model.

Reads the per-step exports from scripts/export_timeseries.py:
  results/timeseries/{baseline,rule18,rl_hydronic_seed0}_ref_3ach_continuous_season.csv
Writes PDF + 300 dpi PNG to results/figures/.

    uv run python scripts/make_day_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "results", "timeseries")
OUT = os.path.join(ROOT, "results", "figures")
TZ = "Europe/Copenhagen"
ZONES = ["room_a", "room_b", "room_c", "room_d"]

DAYS = [
    ("2025-12-03", "fig6_day_mild_dec03", "Wed 3 Dec 2025, mild (+6 °C)"),
    ("2026-01-05", "fig7_day_cold_jan05", "Mon 5 Jan 2026, cold morning (−9.5 °C)"),
    ("2026-02-25", "fig8_day_late_feb25", "Wed 25 Feb 2026, late season"),
]

# Validated categorical slots (dataviz reference palette, light mode).
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
BAND, OCC = "#eef4fb", "#f3f2ee"
C = {  # controller -> (label, colour, linewidth, linestyle, zorder)
    "baseline": ("Tuned model (21 °C)", ORANGE, 1.8, "-", 3),
    "rl": ("RL policy (PPO)", BLUE, 1.8, "-", 4),
    "rule18": ("18 °C supply-air rule", MUTED, 1.0, (0, (3, 2)), 2),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7.2, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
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


def load():
    files = {"baseline": "baseline", "rule18": "rule18", "rl": "rl_hydronic_seed0"}
    out = {}
    for k, stem in files.items():
        d = pd.read_csv(os.path.join(TS, f"{stem}_ref_3ach_continuous_season.csv"), index_col=0)
        d.index = pd.to_datetime(d.index, utc=True).tz_convert(TZ)
        d["P_rad_kW"] = d[[f"P_rad_{z}_W" for z in ZONES]].sum(axis=1) / 1000
        d["P_coil_kW"] = d["P_coil_W"] / 1000
        d["set_mean"] = d[[f"set_{z}" for z in ZONES]].mean(axis=1)
        out[k] = d
    return out


def occupied_spans(day_df):
    """(start, end) timestamps where the occupied comfort band applies."""
    occ = (day_df["band_lo"] >= 18).to_numpy()
    idx = day_df.index
    spans, start = [], None
    for t, o in zip(idx, occ):
        if o and start is None:
            start = t
        if not o and start is not None:
            spans.append((start, t)); start = None
    if start is not None:
        spans.append((start, idx[-1]))
    return spans


def shade(ax, spans):
    for a, b in spans:
        ax.axvspan(a, b, color=OCC, zorder=0, lw=0)


def plot_lines(ax, data, col, order=("rule18", "baseline", "rl"), labels=True):
    for k in order:
        lab, c, lw, ls, z = C[k]
        ax.plot(data[k].index, data[k][col], color=c, lw=lw, ls=ls, zorder=z,
                label=lab if labels else None)


def band(ax, df):
    ax.fill_between(df.index, df["band_lo"], df["band_hi"], step="post", color=BAND,
                    zorder=1, lw=0)
    for edge in ("band_lo", "band_hi"):
        ax.step(df.index, df[edge], where="post", color="#9ec5f4", lw=0.8, zorder=1)


def fmt_time(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18], tz=TZ))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TZ))


def fig_day(data, date, name, title):
    day = {k: d.loc[date] for k, d in data.items()}
    ref = day["baseline"]
    spans = occupied_spans(ref)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 5.4), sharex=True)
    (a_out, a_set), (a_A, a_sw), (a_D, a_P) = axes

    # (a) outdoor
    shade(a_out, spans)
    a_out.plot(ref.index, ref["T_outdoor"], color=INK2, lw=1.4)
    a_out.set_ylabel("°C")
    a_out.set_title("(a) Outdoor temperature", loc="left")

    # (b,c) rooms A (coldest) and D (warmest) against the comfort band
    for ax, z, lab in [(a_A, "room_a", "(b) Room A, the coldest room"),
                       (a_D, "room_d", "(c) Room D, the warmest room")]:
        shade(ax, spans)
        band(ax, ref)
        plot_lines(ax, day, f"T_{z}", labels=False)
        vals = np.concatenate([day[k][f"T_{z}"].to_numpy() for k in day])
        lo, hi = vals.min(), vals.max()
        lo = min(lo - 0.5, 18 - 0.4) if lo < 19.5 else lo - 0.5
        hi = max(hi + 0.5, 24 + 0.4) if hi > 22.5 else hi + 0.5
        ax.set_ylim(lo, hi)
        ax.set_ylabel("°C")
        ax.set_title(lab, loc="left")

    # (d) control actions
    shade(a_set, spans)
    for k in ("rule18", "baseline", "rl"):
        lab, c, lw, ls, z = C[k]
        a_set.plot(day[k].index, day[k]["sa_setpoint_eff"], color=c, lw=lw, ls=ls, zorder=z)
        if k != "rule18":
            a_set.plot(day[k].index, day[k]["set_mean"], color=c, lw=lw, ls=(0, (1, 1.2)), zorder=z)
    a_set.set_ylim(16.5, 27.5)
    x_lab = ref.index[len(ref) // 2]
    a_set.text(x_lab, 26.3, "room setpoints: RL 26 °C", fontsize=6.5, color=INK2, ha="center")
    a_set.text(x_lab, 21.35, "tuned model: 21 °C (economizer may trim supply air)", fontsize=6.5,
               color=INK2, ha="center")
    a_set.text(x_lab, 17.0, "supply air: RL and rule 18 °C", fontsize=6.5, color=INK2, ha="center")
    a_set.set_ylabel("°C")
    a_set.set_title("(d) Control actions (solid: supply air, dotted: room)", loc="left")

    # (e) supply water: the heating-curve consequence of the room setpoints
    shade(a_sw, spans)
    plot_lines(a_sw, day, "T_supply_water", labels=False)
    a_sw.plot(ref.index, day["rl"]["sw_setpoint"], color=BLUE, lw=0.8, ls=(0, (1, 1.5)), zorder=2)
    a_sw.set_ylabel("°C")
    a_sw.set_title("(e) Supply-water temperature (dotted: RL setpoint)", loc="left")

    # (f) heat power: coil vs radiators
    shade(a_P, spans)
    for k in ("rule18", "baseline", "rl"):
        lab, c, lw, ls, z = C[k]
        a_P.plot(day[k].index, day[k]["P_coil_kW"], color=c, lw=lw, ls=ls, zorder=z)
        if k != "rule18":
            a_P.plot(day[k].index, day[k]["P_rad_kW"], color=c, lw=lw, ls=(0, (1, 1.2)), zorder=z)
    a_P.set_ylim(bottom=0)
    a_P.set_ylabel("kW")
    a_P.set_title("(f) Heat power (solid: AHU coil, dotted: radiators)", loc="left")

    for ax in axes.flat:
        fmt_time(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Local time")

    handles = [plt.Line2D([], [], color=C[k][1], lw=C[k][2], ls=C[k][3]) for k in ("baseline", "rl", "rule18")]
    labels = [C[k][0] for k in ("baseline", "rl", "rule18")]
    handles += [plt.Rectangle((0, 0), 1, 1, color=BAND, ec="#9ec5f4", lw=0.8),
                plt.Rectangle((0, 0), 1, 1, color=OCC)]
    labels += ["Comfort band", "Occupied hours"]
    fig.tight_layout(h_pad=0.9, w_pad=1.8, rect=(0, 0, 1, 0.925))
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.96))
    fig.suptitle(title, x=0.01, y=0.995, ha="left", fontsize=9.5, fontweight="bold")
    save(fig, name)


def fig_season(data):
    """Daily-mean temperature of the coldest and warmest room over the season."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharex=True)
    for ax, z, lab in [(axes[0], "room_a", "Room A, daily mean"),
                       (axes[1], "room_d", "Room D, daily mean")]:
        for k in ("rule18", "baseline", "rl"):
            name, c, lw, ls, zz = C[k]
            s = data[k][f"T_{z}"].resample("D").mean()
            ax.plot(s.index, s.values, color=c, lw=lw, ls=ls, zorder=zz, label=name)
        for y in (18, 24):
            ax.axhline(y, color="#9ec5f4", lw=0.9, zorder=1)
        for d, *_ in DAYS:
            t = pd.Timestamp(d, tz=TZ) + pd.Timedelta(hours=12)
            ax.axvline(t, color=INK2, lw=0.6, ls=(0, (1, 2)), zorder=1)
            ax.text(t, 1.0, t.strftime("%-d %b"), transform=ax.get_xaxis_transform(),
                    fontsize=6.3, color=INK2, ha="center", va="bottom")
        ax.set_title(lab, loc="left", pad=12)
        ax.set_ylabel("°C")
        ax.xaxis.set_major_locator(mdates.MonthLocator(tz=TZ))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y", tz=TZ))
    axes[0].set_ylim(16.8, 21.2)
    axes[1].set_ylim(18.5, 24.8)
    axes[1].text(pd.Timestamp("2025-12-06", tz=TZ), 24.15, "occupied-band limit 24 °C",
                 fontsize=6.5, color=INK2, va="bottom")
    axes[0].text(pd.Timestamp("2026-02-27", tz=TZ), 17.05, "occupied-band limit 18 °C",
                 fontsize=6.5, color=INK2, va="bottom", ha="right")
    h, l = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.tight_layout(w_pad=2.0, rect=(0, 0, 1, 0.88))
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.0))
    save(fig, "fig9_season_room_drift")


if __name__ == "__main__":
    data = load()
    for d, name, title in DAYS:
        fig_day(data, d, name, title)
    fig_season(data)
    print("figures written to", OUT)
