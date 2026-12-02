"""Figura: importancia de cada banda y exactitud segun el numero de bandas (MLP, dia dejado fuera)."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TAB = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/tables"
FIG = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results/figures"; FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
I = pd.read_csv(TAB / "bandas_importancia_permutacion.csv"); S = pd.read_csv(TAB / "bandas_seleccion_MLP.csv")
L = pd.read_csv(TAB / "bandas_seleccion_LDA.csv")
REG = [(545, 575, "verde"), (640, 695, "rojo"), (700, 755, "borde rojo"), (760, 915, "infrarrojo cercano")]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
a = ax[0]
for x0, x1, nm in REG:
    a.axvspan(x0, x1, color="#f4f4f4", zorder=0)
    a.text((x0 + x1) / 2, 0.99, nm, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=7.5, color="#888")
sel6 = [float(b) for b in S.loc[S.k == 6, "bandas"].iloc[0].split()]
cols = ["#257de0" if any(abs(w - s) < 1 for s in sel6) else "#9dc8f7" for w in I.banda_nm]
a.bar(I.banda_nm, I.caida_exactitud, width=22, color=cols, edgecolor="white", linewidth=1.5)
a.errorbar(I.banda_nm, I.caida_exactitud, yerr=I.sd, fmt="none", ecolor="#555", lw=1)
a.set_xlabel("longitud de onda (nm)"); a.set_ylabel("caída de exactitud al desordenar la banda")
a.set_title("Importancia de cada banda (MLP de 12 bandas)", fontsize=10.5); a.set_ylim(0, 0.55); a.grid(axis="y", color="#eee"); a.set_axisbelow(True)
a.legend([plt.Rectangle((0, 0), 1, 1, color="#257de0"), plt.Rectangle((0, 0), 1, 1, color="#9dc8f7")],
         ["en el subconjunto de 6 bandas", "resto"], frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.93))
a = ax[1]
M = [("MLP_exactitud_bal", "agente, 4 clases", "#257de0"), ("MLP_deteccion", "contaminado vs limpio", "#00b894"),
     ("MLP_agente_temprano", "agente correcto días 0–1", "#f47230"), ("MLP_falsas_alarmas", "falsas alarmas", "#9c9c9c")]
for c, nm, col in M:
    a.plot(S.k, S[c], color=col, lw=2, marker="o", ms=5)
    a.annotate(nm, (S.k.iloc[-1], S[c].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color="#333")
for k, b in zip(L.k, L.banda_agregada_nm):
    a.annotate(f"+{b:.0f}", (k, 0.02), ha="center", fontsize=7, color="#777")
a.axvline(6, color="#bbb", ls="--", lw=1)
a.set_xticks(range(1, 13)); a.set_xlim(0.5, 15.5); a.set_ylim(0, 1.02); a.grid(color="#eee")
a.set_xlabel("número de bandas (en el orden de la selección hacia adelante; abajo, la banda que se añade)")
a.set_ylabel("exactitud balanceada / proporción"); a.set_title("¿Cuántas bandas hacen falta? (MLP, día dejado fuera)", fontsize=10.5)
fig.tight_layout(); fig.savefig(FIG / "fig_seleccion_bandas.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_seleccion_bandas.pdf", bbox_inches="tight"); print("ok")
