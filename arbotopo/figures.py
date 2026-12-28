"""Static figures for the risk-score paper (PNG + PDF)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import phenotypes as P, riskscore as R
from .panels import DER, ROOT

FIG = ROOT / "paper" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 120})
LABEL = {"FEBRE": "Fever", "MIALGIA": "Myalgia", "CEFALEIA": "Headache", "EXANTEMA": "Rash", "VOMITO": "Vomiting",
         "NAUSEA": "Nausea", "DOR_COSTAS": "Back pain", "CONJUNTVIT": "Conjunctivitis", "ARTRITE": "Arthritis",
         "ARTRALGIA": "Arthralgia", "PETEQUIA_N": "Petechiae", "LEUCOPENIA": "Leucopenia", "LACO": "Positive tourniquet test",
         "DOR_RETRO": "Retro-orbital pain", "DIABETES": "Diabetes", "HEMATOLOG": "Haematological disease",
         "HEPATOPAT": "Liver disease", "RENAL": "Chronic kidney disease", "HIPERTENSA": "Hypertension",
         "ACIDO_PEPT": "Peptic acid disease", "AUTO_IMUNE": "Autoimmune disease", "male": "Male sex"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight"); fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight"); plt.close(fig)


def fig_forest():
    t = pd.read_csv(R.OUT / "dengue_death_score_table.csv")
    t["label"] = [LABEL.get(x, x.replace("age ", "Age ")) for x in t["term"]]
    t = t.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.2, 7.2))
    y = np.arange(len(t))
    ax.hlines(y, t["or_lo"], t["or_hi"], color=BLUE, lw=2)
    ax.plot(t["odds_ratio"], y, "o", color=BLUE, ms=6, mec="white", mew=1)
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_xscale("log"); ax.set_xticks([0.1, 0.25, 0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "8", "16"])
    ax.set_yticks(y); ax.set_yticklabels(t["label"]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Adjusted odds ratio for death (95% CI), log scale")
    for yi, p in zip(y, t["points"]):
        ax.text(1.02, yi, f"{p:+d}" if p else "0", transform=ax.get_yaxis_transform(), va="center", ha="left", color=INK)
    ax.text(1.02, len(t) - 0.2, "Points", transform=ax.get_yaxis_transform(), ha="left", va="bottom", color=INK2)
    ax.set_title("Predictors of death recorded at notification\nDevelopment seasons 2015–2021 (reference age 15–29)", loc="left", fontsize=10)
    save(fig, "fig1_score_forest")


def fig_seasons():
    a = pd.read_csv(R.OUT / "dengue_death_conf_auc.csv")
    a = a[a["subset"].str.startswith("season")].copy(); a["year"] = a["subset"].str[-4:].astype(int)
    series = [("boosting (same inputs)", "Gradient boosting", AQUA, "s"), ("integer score", "Integer score", BLUE, "o"),
              ("simple (age, sex, comorbidity count)", "Age, sex, comorbidity count", ORANGE, "D")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (m, lab, c, mk) in enumerate(series):
        d = a[a["model"] == m].sort_values("year"); x = d["year"] + (i - 1) * 0.16
        ax.vlines(x, d["lo"], d["hi"], color=c, lw=2)
        ax.plot(x, d["auc"], mk, color=c, ms=6, mec="white", mew=1, label=lab)
    ax.set_ylim(0.70, 0.90); ax.set_xticks(sorted(a["year"].unique())); ax.grid(axis="x", visible=False)
    ax.set_ylabel("AUC for death (95% CI)"); ax.set_xlabel("Confirmation season (2026 is preliminary data)")
    ax.legend(loc="lower left", ncol=3, fontsize=8, handletextpad=0.3, columnspacing=1.2)
    ax.set_title("Discrimination held in every later season", loc="left", fontsize=10)
    save(fig, "fig2_auc_by_season")


def fig_bands():
    b = pd.read_csv(R.OUT / "dengue_death_score_bands_course.csv")
    d = pd.read_csv(R.OUT / "dengue_death_conf_score_distribution.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.5), gridspec_kw={"wspace": 0.32})
    x = np.arange(len(b))
    a1.bar(x, b["death_per_1000"], width=0.62, color=BLUE)
    for xi, v, n in zip(x, b["death_per_1000"], b["n"]):
        a1.text(xi, v + 0.6, f"{v:.1f}" if v >= 1 else f"{v:.2f}", ha="center", va="bottom", color=INK)
        a1.text(xi, -0.115, f"{100 * n / b['n'].sum():.1f}% of\npatients", ha="center", va="top", color=INK2, fontsize=7, transform=a1.get_xaxis_transform())
    a1.set_xticks(x); a1.set_xticklabels(b["band"]); a1.grid(axis="x", visible=False)
    a1.set_ylabel("Deaths per 1,000 patients"); a1.set_xlabel("Score at notification", labelpad=24)
    a1.set_title("A  Risk of death by score band", loc="left", fontsize=10)
    a2.plot(100 * d["cum_patients"], 100 * d["cum_events"], color=BLUE, lw=2)
    a2.plot([0, 100], [0, 100], color=AXIS, lw=1)
    for q in (1, 5, 20):
        v = np.interp(q, 100 * d["cum_patients"], 100 * d["cum_events"])
        a2.plot(q, v, "o", color=BLUE, ms=6, mec="white", mew=1)
        a2.annotate(f"top {q}% → {v:.0f}% of deaths", (q, v), xytext=(q + 6, v - 7), color=INK, fontsize=8, arrowprops={"arrowstyle": "-", "color": AXIS})
    a2.set_xlabel("Patients flagged, highest score first (%)"); a2.set_ylabel("Deaths captured (%)")
    a2.set_xlim(0, 100); a2.set_ylim(0, 100); a2.set_title("B  Share of deaths captured", loc="left", fontsize=10)
    save(fig, "fig3_risk_and_capture")


def fig_calibration():
    v = pd.read_csv(R.OUT / "dengue_death_calibration_percentiles.csv")
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    lim = [0.03, 60]
    ax.plot(lim, lim, color=AXIS, lw=1)
    ax.plot(1000 * v["pred"], 1000 * v["obs"].clip(lower=3e-5), "o", color=BLUE, ms=4.5, mec="white", mew=0.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Predicted deaths per 1,000 (model from 2015–2021)"); ax.set_ylabel("Observed deaths per 1,000 (2022–2026)")
    ax.set_title("Calibration by percentile of predicted risk", loc="left", fontsize=10)
    ax.text(0.04, 0.93, "No recalibration applied", transform=ax.transAxes, color=INK2, fontsize=8)
    save(fig, "fig4_calibration")


def fig_age():
    rows = []
    for dis in ("dengue", "chikungunya"):
        c = pd.read_parquet(DER / f"cells_{dis}_conf.parquet"); c["band"] = c["key"] & 7
        g = c.groupby("band")[["death", "cure"]].sum()
        rows.append((dis, 1000 * g["death"] / (g["death"] + g["cure"]), g["death"]))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=False, gridspec_kw={"wspace": 0.22})
    for ax, (dis, r, n), c, t in zip(axes, rows, (BLUE, ORANGE), ("A  Dengue: one high-risk region", "B  Chikungunya: two (under-5s and elderly)")):
        x = np.arange(P.NB); ax.bar(x, r, width=0.62, color=c)
        for xi, v in zip(x, r):
            ax.text(xi, v + r.max() * 0.015, f"{v:.2f}" if v < 10 else f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(x); ax.set_xticklabels(R.BANDS); ax.grid(axis="x", visible=False)
        ax.set_xlabel("Age group (years)"); ax.set_title(t, loc="left", fontsize=10)
    axes[0].set_ylabel("Deaths per 1,000 patients, 2022–2026")
    save(fig, "fig5_age_risk_two_diseases")


def fig_clustering():
    fr = json.loads((ROOT / "results" / "phenotypes" / "dengue_frozen.json").read_text())
    a = pd.read_csv(ROOT / "results" / "phenotypes" / "dengue_conf_auc.csv"); a = a[a["outcome"] == "death"].set_index("model")
    meth = [("mapper", "Mapper", BLUE), ("lca", "Latent class analysis", ORANGE), ("kmeans", "k-means", AQUA)]
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    for k, lab, c in meth:
        x, sd = fr["stability_ari"][k]; r = a.loc[f"{k} label only"]
        ax.errorbar(x, r["auc"], xerr=sd, yerr=[[r["auc"] - r["lo"]], [r["hi"] - r["auc"]]], fmt="o", color=c, ms=7, mec="white", mew=1, lw=2)
        ax.annotate(lab, (x, r["auc"]), xytext=(0, 10), textcoords="offset points", ha="center", color=INK, fontsize=8.5)
    ax.set_xlim(0.45, 1.02); ax.set_ylim(0.72, 0.83)
    ax.set_xlabel("Stability (bootstrap adjusted Rand index)"); ax.set_ylabel("AUC for death from group label alone")
    ax.set_title("Mapper groups: most stable, least informative\n31 groups each; confirmation seasons", loc="left", fontsize=10)
    save(fig, "figS1_clustering_tradeoff")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_forest, fig_seasons, fig_bands, fig_calibration, fig_age, fig_clustering):
        f(); print(f.__name__, "ok")
