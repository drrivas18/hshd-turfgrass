"""Mapas de indices de vegetacion (metodo A, 10 ms) en cuadricula agente x sesion.

NDVI      = (R842 - R653) / (R842 + R653)
NDRE      = (R842 - R716) / (R842 + R716)   (borde rojo, sensible a estres temprano)
Salida: data/interim/indices_A/<id>.npz y results/figures/fig_mapas_<indice>.png/.pdf
"""
import csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data/interim/reflectancia_A"; OUT = ROOT / "data/interim/indices_A"; OUT.mkdir(exist_ok=True)
cat = [r for r in csv.DictReader(open(ROOT / "docs/catalogo_dataset.csv")) if r["exp_ms"] == "10.0"]
wl = None
for r in cat:
    z = np.load(IN / f"{r['id']}.npz"); R = z["R"].astype(np.float32); wl = list(np.round(z["wl"], 1))
    b = lambda w: R[wl.index(w)]
    ndvi = (b(842.1) - b(652.6)) / (b(842.1) + b(652.6) + 1e-6)
    ndre = (b(842.1) - b(715.8)) / (b(842.1) + b(715.8) + 1e-6)
    rgb = np.stack([b(652.6), b(557.9), b(589.5)], -1)
    np.savez_compressed(OUT / f"{r['id']}.npz", ndvi=ndvi.astype(np.float16), ndre=ndre.astype(np.float16),
                        rgb=rgb.astype(np.float16), bbox=z["bbox"])
AG = [("m", "Limpio"), ("g", "Gasolina"), ("d", "Thinner"), ("a", "Aceite")]
COLS = [("pre", "Antes"), (0, "Día 0"), (1, "Día 1"), (2, "Día 2"), (4, "Día 4"), (5, "Día 5"), (6, "Día 6"), (7, "Día 7")]
def celda(ag, col):
    for r in cat:
        if r["agente"] != ag: continue
        if col == "pre" and r["estado"] == "pre_contaminacion": return r["id"]
        if col != "pre" and r["estado"] != "pre_contaminacion" and int(r["dia"]) == col: return r["id"]
for idx, lim, lab in [("ndvi", (0, 0.8), "NDVI (842/653 nm)"), ("ndre", (0, 0.5), "NDRE (842/716 nm)"), ("rgb", None, "")]:
    fig, ax = plt.subplots(4, 8, figsize=(16, 8.6))
    for i, (ag, an) in enumerate(AG):
        for j, (col, cn) in enumerate(COLS):
            a = ax[i, j]; a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if i == 0: a.set_title(cn, fontsize=10)
            if j == 0: a.set_ylabel(an, fontsize=10)
            cid = celda(ag, col)
            if cid is None: continue
            z = np.load(OUT / f"{cid}.npz"); v = z[idx].astype(np.float32)
            if idx == "rgb":
                im = a.imshow(np.clip(v / 0.35, 0, 1) ** 0.8)
            else:
                im = a.imshow(v, cmap="Greens", vmin=lim[0], vmax=lim[1])
            a.text(6, 30, cid, fontsize=7, color="white" if idx == "rgb" else "#333")
    if idx != "rgb":
        cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.set_label(lab)
    fig.suptitle({"ndvi": "NDVI por agente y día (método A, 10 ms)", "ndre": "Índice de borde rojo NDRE por agente y día (método A, 10 ms)",
                  "rgb": "Falso color (653 / 558 / 590 nm) por agente y día (método A, 10 ms)"}[idx], fontsize=12)
    fig.savefig(ROOT / f"results/figures/fig_mapas_{idx}.png", dpi=110, bbox_inches="tight")
    fig.savefig(ROOT / f"results/figures/fig_mapas_{idx}.pdf", dpi=150, bbox_inches="tight"); plt.close(fig)
print("ok")
