"""Figuras de las mascaras automaticas: contorno sobre falso color y area afectada por dia."""
import csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
IND = ROOT / "data/interim/indices_A"; MSK = ROOT / "data/interim/mascaras_auto"
cat = [r for r in csv.DictReader(open(ROOT / "docs/catalogo_dataset.csv")) if r["exp_ms"] == "10.0"]
AG = [("m", "Limpio"), ("g", "Gasolina"), ("d", "Thinner"), ("a", "Aceite")]
COLS = [("pre", "Antes"), (0, "Día 0"), (1, "Día 1"), (2, "Día 2"), (4, "Día 4"), (5, "Día 5"), (6, "Día 6"), (7, "Día 7")]
def celda(ag, col):
    for r in cat:
        if r["agente"] != ag: continue
        if col == "pre" and r["estado"] == "pre_contaminacion": return r["id"]
        if col != "pre" and r["estado"] != "pre_contaminacion" and int(r["dia"]) == col: return r["id"]
fig, ax = plt.subplots(4, 8, figsize=(16, 8.6))
for i, (ag, an) in enumerate(AG):
    for j, (col, cn) in enumerate(COLS):
        a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(cn, fontsize=10)
        if j == 0: a.set_ylabel(an, fontsize=10)
        cid = celda(ag, col)
        if cid is None: continue
        rgb = np.load(IND / f"{cid}.npz")["rgb"].astype(np.float32); m = np.load(MSK / f"{cid}.npz")["mask"]
        a.imshow(np.clip(rgb / 0.35, 0, 1) ** 0.8)
        a.contour(m, levels=[0.5], colors="#ffd400", linewidths=1.0)
        a.text(6, 30, cid, fontsize=7, color="white")
fig.suptitle("Zona afectada propuesta (amarillo): NDVI suavizado (51 px) < percentil 1 de la bandeja antes de contaminar", fontsize=12)
fig.savefig(ROOT / "results/figures/fig_mascaras_auto.png", dpi=110, bbox_inches="tight")
fig.savefig(ROOT / "results/figures/fig_mascaras_auto.pdf", dpi=150, bbox_inches="tight"); plt.close(fig)

A = list(csv.DictReader(open(ROOT / "results/tables/area_afectada.csv")))
COL = {"m": "#257de0", "g": "#f47230", "d": "#00b894", "a": "#d28e05"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, (campo, yl) in enumerate([("area_afectada_pct", "área afectada (% de la bandeja)"),
                                  ("ndvi_mediana_bandeja", "NDVI mediano de la bandeja")]):
    a = ax[k]
    for ag, an in AG:
        s = sorted([r for r in A if r["agente"] == ag and r["estado"] != "pre_contaminacion"], key=lambda r: int(r["dia"]))
        x = [int(r["dia"]) for r in s]; y = [float(r[campo]) for r in s]
        a.plot(x, y, color=COL[ag], lw=2, marker="o", ms=5, label=an)
        dy = {"g": 6, "d": -6}.get(ag, 0) if campo == "area_afectada_pct" else {"g": 5, "d": -5}.get(ag, 0)
        a.annotate(an, (x[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.5, color="#333")
    a.set_xticks([0, 1, 2, 3, 4, 5, 6, 7]); a.set_xlabel("días desde la contaminación (sin captura el día 3)")
    a.set_ylabel(yl); a.grid(color="#eee"); a.set_xlim(-0.3, 8.2)
ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig(ROOT / "results/figures/fig_evolucion_area_ndvi.png", dpi=200, bbox_inches="tight")
fig.savefig(ROOT / "results/figures/fig_evolucion_area_ndvi.pdf", bbox_inches="tight"); print("ok")
