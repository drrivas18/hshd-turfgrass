"""Figuras de la comparacion de calibraciones (PNG 200 dpi + PDF vectorial)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # carpeta del proyecto HSHD_Cesped
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
MET = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
NOM = {"A": "A híbrida", "B": "B solo NIR", "C": "C forma (SNV)"}

# Figura 1: metricas
T = pd.read_csv(ROOT / "results/tables/comparacion_calibraciones.csv")
M5 = pd.read_csv(ROOT / "results/tables/comparacion_M5_misma_bandeja.csv", index_col=0)
paneles = [("M3_agente_LDA", "Agente, 4 clases (LDA)\nexactitud balanceada, día fuera"),
           ("M3_agente_RF", "Agente, 4 clases (RF)\nexactitud balanceada, día fuera"),
           ("M4_deteccion_LDA", "Contaminado vs limpio (LDA)\nexactitud balanceada, día fuera"),
           ("M5", "Misma bandeja antes/después\n(día 0, media g, d, a)"),
           ("M2_bandejas_limpias_dia0", "Bandejas limpias, día 0\n(más bajo = mejor; azar 0,25)")]
fig, ax = plt.subplots(1, 5, figsize=(13, 3.2), sharey=True)
for a, (k, t) in zip(ax, paneles):
    vals = [M5[m].mean() if k == "M5" else float(T.loc[T.metodo == NOM[m], k].iloc[0]) for m in "ABC"]
    bars = a.bar(range(3), vals, color=[MET[m] for m in "ABC"], width=0.62, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals): a.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5, color="#333")
    a.set_xticks(range(3), ["A", "B", "C"]); a.set_title(t, fontsize=8.5, color="#333")
    if k == "M2_bandejas_limpias_dia0": a.axhline(0.25, color="#999", lw=1, ls="--")
    a.set_ylim(0, 1.08); a.grid(axis="y", color="#eee"); a.set_axisbelow(True)
ax[0].set_ylabel("exactitud balanceada")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=MET[m]) for m in "ABC"], [NOM[m] for m in "ABC"],
           loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
fig.tight_layout(); fig.savefig(FIG / "fig_comparacion_metricas.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_comparacion_metricas.pdf", bbox_inches="tight"); plt.close(fig)

# Figura 2: firma media del centro de cada bandeja por dia, para cada metodo
AG = {"m": "Limpio (control)", "g": "Gasolina", "d": "Thinner", "a": "Aceite de motor"}
ramp = ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0f4a96", "#0e3d7e"]
for m in "ABC":
    d = pd.read_csv(ROOT / f"data/processed/pixeles_metodo_{m}_10ms.csv.gz")
    d = d[(~d.saturado) & (d.region == "centro")]
    B = [c for c in d if c.startswith("R_")]; wl = [float(c[2:]) for c in B]
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for a, (ag, t) in zip(ax, AG.items()):
        s = d[d.agente == ag]
        pre = s[s.estado == "pre_contaminacion"]
        if len(pre): a.plot(wl, pre[B].median(), color="#9c9c9c", lw=2, ls="--", label="antes de contaminar")
        post = s[s.estado != "pre_contaminacion"]
        for i, (dia, g) in enumerate(post.groupby("dia")):
            a.plot(wl, g[B].median(), color=ramp[i], lw=2, marker="o", ms=3, label=f"día {dia}")
        a.set_title(t, fontsize=10, color="#333"); a.set_xlabel("longitud de onda (nm)"); a.grid(color="#eee")
    ax[0].set_ylabel({"A": "reflectancia relativa", "B": "reflectancia (panel)", "C": "SNV (adim.)"}[m])
    h, l = ax[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=8, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=8.5)
    fig.suptitle(f"Mediana del centro de la bandeja por día · método {NOM[m]} · 10 ms", y=1.12, fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / f"fig_firmas_dia_metodo_{m}.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIG / f"fig_firmas_dia_metodo_{m}.pdf", bbox_inches="tight"); plt.close(fig)
print("ok")
