"""Figuras del modelo por pixel: mapas de clase predicha (MLP, dia dejado fuera) y metricas por dia."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RED = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim/reducidos_4x4.npz"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
RES = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "results"
FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
Z = np.load(RED); M = np.load(RES / "tables/mapas_prediccion_MLP.npz")
cat = pd.read_csv(CAT); cat = cat[cat.exp_ms == 10]
COLS4 = ["#257de0", "#f47230", "#00b894", "#f2a600"]; NOM = ["Limpio", "Gasolina", "Thinner", "Aceite"]
cmap = ListedColormap(COLS4)
AG = [("m", "Limpio"), ("g", "Gasolina"), ("d", "Thinner"), ("a", "Aceite")]
COLS = [("pre", "Antes"), (0, "Día 0"), (1, "Día 1"), (2, "Día 2"), (4, "Día 4"), (5, "Día 5"), (6, "Día 6"), (7, "Día 7")]
def celda(ag, col):
    s = cat[cat.agente == ag]
    s = s[s.estado == "pre_contaminacion"] if col == "pre" else s[(s.estado != "pre_contaminacion") & (s.dia == col)]
    return None if s.empty else s.id.iloc[0]
fig, ax = plt.subplots(4, 8, figsize=(16, 8.8))
for i, (ag, an) in enumerate(AG):
    for j, (col, cn) in enumerate(COLS):
        a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(cn, fontsize=10)
        if j == 0: a.set_ylabel(an, fontsize=10)
        cid = celda(ag, col)
        if cid is None: continue
        R = Z[f"R_{cid}"].astype(np.float32); gris = R[9]                  # 842 nm como fondo
        a.imshow(gris, cmap="gray", vmin=0, vmax=np.percentile(gris, 99))
        c = M[f"clase_{cid}"].astype(float); c[c < 0] = np.nan
        a.imshow(c, cmap=cmap, vmin=-0.5, vmax=3.5, alpha=0.62, interpolation="nearest")
        frac = [np.nanmean(c == k) for k in range(4)]
        a.text(3, 12, cid, fontsize=7, color="white")
fig.legend([Patch(color=c) for c in COLS4], NOM, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("Clase predicha por píxel (red neuronal MLP entrenada sin el día de cada imagen) · método A, 10 ms, bloques de 4×4 px", fontsize=12)
fig.savefig(FIG / "fig_mapas_prediccion_MLP.png", dpi=110, bbox_inches="tight")
fig.savefig(FIG / "fig_mapas_prediccion_MLP.pdf", dpi=150, bbox_inches="tight"); plt.close(fig)

T = pd.read_csv(RES / "tables/modelo_pixel_por_dia.csv"); S = pd.read_csv(RES / "tables/modelo_pixel_resumen.csv")
MC = {"LDA": "#257de0", "RF": "#f47230", "MLP": "#00b894"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]
for nm, c in MC.items():
    s = T[T.modelo == nm]
    a.plot(s.dia_prueba, s.exactitud_bal, color=c, lw=2, marker="o", ms=5, label=nm)
    a.annotate(nm, (s.dia_prueba.iloc[-1], s.exactitud_bal.iloc[-1]), xytext=(6, {"LDA": 6, "RF": 0, "MLP": -6}[nm]),
               textcoords="offset points", va="center", fontsize=8.5, color="#333")
a.axhline(0.25, color="#999", ls="--", lw=1); a.text(0, 0.27, "azar (4 clases)", fontsize=8, color="#777")
a.set_xticks([0, 1, 2, 3, 4, 5, 6, 7]); a.set_ylim(0, 1); a.set_xlim(-0.3, 7.8)
a.set_xlabel("día dejado fuera (prueba)"); a.set_ylabel("exactitud balanceada, 4 clases"); a.grid(color="#eee")
a.legend(frameon=False, fontsize=8.5, loc="lower left")
a = ax[1]
met = [("exactitud_bal_global", "Agente\n(4 clases)"), ("deteccion_contaminado", "Contaminado\nvs limpio"),
       ("recall_temprano_dias01", "Agente correcto\ndías 0–1"), ("deteccion_temprana_dias01", "Detectado\ndías 0–1"),
       ("falsos_positivos_limpio", "Falsas alarmas\nen limpio")]
w = 0.26
for k, (nm, c) in enumerate(MC.items()):
    v = [float(S.loc[S.modelo == nm, m].iloc[0]) for m, _ in met]
    xs = np.arange(len(met)) + (k - 1) * w
    a.bar(xs, v, width=w, color=c, edgecolor="white", linewidth=1.5, label=nm)
    for x, y in zip(xs, v): a.text(x, y + 0.015, f"{y:.2f}", ha="center", fontsize=7, color="#333", rotation=90)
a.set_xticks(range(len(met)), [t for _, t in met], fontsize=8); a.set_ylim(0, 1.12); a.grid(axis="y", color="#eee"); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=8.5, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); fig.savefig(FIG / "fig_modelo_pixel_metricas.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_modelo_pixel_metricas.pdf", bbox_inches="tight"); print("ok")
