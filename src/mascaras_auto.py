"""Mascaras automaticas de la zona afectada (propuesta para revision manual).

Criterio: NDVI suavizado (ventana 51 px) por debajo del percentil 1 del NDVI suavizado de la
MISMA bandeja antes de contaminar (dia 0, sesion previa). Para el control se usa su propio dia 0,
como prueba de falsos positivos. Solo dentro de la bandeja, a 40 px del borde plastico (su sombra baja el NDVI).
Salida: data/interim/mascaras_auto/<id>.npz (mask uint8, umbral) y results/tables/area_afectada.csv
"""
import csv, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
IND = ROOT / "data/interim/indices_A"; OUT = ROOT / "data/interim/mascaras_auto"; OUT.mkdir(exist_ok=True)
cat = [r for r in csv.DictReader(open(ROOT / "docs/catalogo_dataset.csv")) if r["exp_ms"] == "10.0"]
meta = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/interim/muestras_meta.csv"))}
K = 51

def suav(a, k=K):
    p = k // 2; a = np.pad(a.astype(np.float64), p, mode="edge")
    c = a.cumsum(0).cumsum(1); c = np.pad(c, ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)

def bandeja(cid, shape, bbox):
    m = meta[cid]; y0, y1, x0, x1 = [int(m[k]) for k in ("bandeja_y0", "bandeja_y1", "bandeja_x0", "bandeja_x1")]
    t = np.zeros(shape, bool); oy, ox = int(bbox[0]), int(bbox[2])
    t[y0 - oy + 40:y1 - oy - 40, x0 - ox + 40:x1 - ox - 40] = True   # 40 px lejos del borde: evita la sombra del plastico
    return t

ref = {}
for r in cat:
    if r["estado"] == "pre_contaminacion" or (r["agente"] == "m" and r["dia"] == "0"):
        z = np.load(IND / f"{r['id']}.npz"); s = suav(z["ndvi"].astype(np.float32))
        ref[r["agente"]] = float(np.percentile(s[bandeja(r["id"], s.shape, z["bbox"])], 1))
print("umbrales:", {k: round(v, 3) for k, v in ref.items()})
rows = []
for r in cat:
    z = np.load(IND / f"{r['id']}.npz"); s = suav(z["ndvi"].astype(np.float32))
    t = bandeja(r["id"], s.shape, z["bbox"])
    mask = (s < ref[r["agente"]]) & t
    np.savez_compressed(OUT / f"{r['id']}.npz", mask=mask.astype(np.uint8), umbral=ref[r["agente"]], bbox=z["bbox"])
    rows.append(dict(id=r["id"], agente=r["agente"], estado=r["estado"], dia=int(r["dia"]),
                     area_afectada_pct=round(100 * mask.sum() / t.sum(), 2),
                     ndvi_mediana_bandeja=round(float(np.median(z["ndvi"].astype(np.float32)[t])), 3)))
with open(ROOT / "results/tables/area_afectada.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for x in rows: print(x["id"], x["estado"][:4], x["dia"], x["area_afectada_pct"], x["ndvi_mediana_bandeja"])
