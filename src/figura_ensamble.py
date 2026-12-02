"""Figura: exactitud por dia de MLP, CNN 3D y su ensamble (todos los pixeles con etiqueta debil)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TAB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/tables"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
R = pd.read_csv(TAB / "ensamble_mlp_cnn3d.csv")
COL = {"MLP": "#257de0", "CNN3D": "#f2a600", "Ensamble": "#00b894"}
NOM = {"MLP": "MLP (espectral)", "CNN3D": "CNN 3D (espectro + vecindario)", "Ensamble": "Ensamble (mayor confianza)"}
dias = [0, 1, 2, 4, 5, 6, 7]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
a = ax[0]
a.axvspan(-0.4, 1.4, color="#f4f4f4", zorder=0); a.text(0.5, 0.53, "etapa temprana", ha="center", fontsize=8, color="#888")
for m in ["MLP", "CNN3D", "Ensamble"]:
    v = [float(R.loc[R.modelo == m, f"dia_{d}"].iloc[0]) for d in dias]
    a.plot(dias, v, color=COL[m], lw=2.2, marker="o", ms=5, ls="--" if m == "Ensamble" else "-", label=NOM[m])
a.set_xticks(range(8)); a.set_ylim(0.5, 1.0); a.set_xlim(-0.4, 7.4); a.grid(color="#eee")
a.set_xlabel("día dejado fuera (sin captura el día 3)"); a.set_ylabel("exactitud balanceada, 4 clases")
a.legend(frameon=False, fontsize=8.5, loc="lower center"); a.set_title("Exactitud por día", fontsize=10.5)
a = ax[1]
met = [("exactitud_bal", "Agente\n(4 clases)"), ("deteccion", "Contaminado\nvs limpio"),
       ("agente_temprano_dias01", "Agente correcto\ndías 0–1"), ("falsas_alarmas", "Falsas alarmas\nen limpio")]
w = 0.26
for k, m in enumerate(["MLP", "CNN3D", "Ensamble"]):
    v = [float(R.loc[R.modelo == m, c].iloc[0]) for c, _ in met]; xs = np.arange(len(met)) + (k - 1) * w
    a.bar(xs, v, width=w, color=COL[m], edgecolor="white", linewidth=1.5, hatch="//" if m == "Ensamble" else None)
    for x, y_ in zip(xs, v): a.text(x, y_ + 0.015, f"{y_:.2f}", ha="center", fontsize=7, rotation=90, color="#333")
a.set_xticks(range(len(met)), [t for _, t in met], fontsize=8); a.set_ylim(0, 1.12)
a.grid(axis="y", color="#eee"); a.set_axisbelow(True); a.set_title("Resumen", fontsize=10.5)
fig.suptitle("MLP, CNN 3D y su ensamble · evaluados sobre los 797 108 píxeles con etiqueta débil, cada día con el modelo que no lo vio",
             fontsize=11, y=1.02)
fig.tight_layout(); fig.savefig(FIG / "fig_ensamble_mlp_cnn3d.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_ensamble_mlp_cnn3d.pdf", bbox_inches="tight"); print("ok")
