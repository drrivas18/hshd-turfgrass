"""Figura: rendimiento por exposicion de prueba (10, 15, 20 ms) para cada modelo y escenario de entrenamiento."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TAB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/tables"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
R = pd.read_csv(TAB / "robustez_exposicion.csv")
COL = {"LDA": "#9dc8f7", "RF": "#6aabf1", "MLP": "#257de0"}
MET = [("exactitud_bal", "Agente (4 clases)"), ("deteccion", "Contaminado vs limpio"),
       ("agente_temprano_dias01", "Agente correcto días 0–1"), ("falsas_alarmas", "Falsas alarmas en limpio")]
fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharey=False)
for a, (c, t) in zip(axs, MET):
    for nm in ["LDA", "RF", "MLP"]:
        for esc, ls, mk in [("entrena_10ms", "-", "o"), ("entrena_todas", "--", "s")]:
            s = R[(R.modelo == nm) & (R.escenario == esc)].sort_values("exp_prueba_ms")
            a.plot(s.exp_prueba_ms, s[c], color=COL[nm], lw=2, ls=ls, marker=mk, ms=5)
    a.set_xticks([10, 15, 20]); a.set_xlabel("exposición de prueba (ms)"); a.set_title(t, fontsize=10); a.grid(color="#eee")
    a.set_ylim(0, 0.3) if c == "falsas_alarmas" else a.set_ylim(0.4, 1.0)
axs[0].set_ylabel("exactitud balanceada / proporción")
from matplotlib.lines import Line2D
h = [Line2D([0], [0], color=COL[n], lw=2) for n in COL] + [Line2D([0], [0], color="#555", lw=2, ls="-", marker="o"),
                                                          Line2D([0], [0], color="#555", lw=2, ls="--", marker="s")]
fig.legend(h, list(COL) + ["entrenado solo con 10 ms", "entrenado con 10 + 15 + 20 ms"], loc="upper center", ncol=5,
           frameon=False, bbox_to_anchor=(0.5, 1.08))
fig.suptitle("Robustez a la exposición: cada día evaluado con un modelo que no lo vio", y=1.15, fontsize=11.5)
fig.tight_layout(); fig.savefig(FIG / "fig_robustez_exposicion.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_robustez_exposicion.pdf", bbox_inches="tight"); print("ok")
