"""Aplica las tres calibraciones a las muestras de pixeles y guarda un dataset por metodo.

Salida: data/processed/pixeles_metodo_{A,B,C}_10ms.csv.gz (una fila por pixel)
Columnas: id, agente, estado, dia, region, y, x, R_<nm> por banda.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
from calibracion import metodo_A, metodo_B, metodo_C, bandas, forma_borde

ROOT = Path(__file__).resolve().parents[1]   # carpeta del proyecto HSHD_Cesped
MUES = ROOT / "data/interim/muestras"; OUT = ROOT / "data/processed"; OUT.mkdir(exist_ok=True)
cat = pd.read_csv(ROOT / "docs/catalogo_dataset.csv")
cat = cat[cat.exp_ms == 10]

tablas = {"A": [], "B": [], "C": []}
for r in cat.itertuples():
    z = np.load(MUES / f"{r.id}.npz")
    for region in ("centro", "esquinas"):
        X = z[region]; yx = z[f"{region}_yx"]
        sal = {"A": metodo_A(X, z["panel"], z["borde"], forma_borde(r.id)),
               "B": metodo_B(X, z["panel"]),
               "C": metodo_C(X, z["gain"])}
        for m, R in sal.items():
            df = pd.DataFrame(R, columns=[f"R_{w:.1f}" for w in bandas(m)])
            df.insert(0, "x", yx[:, 1]); df.insert(0, "y", yx[:, 0])
            df.insert(0, "region", region); df.insert(0, "dia", r.dia)
            df.insert(0, "estado", r.estado); df.insert(0, "agente", r.agente)
            df.insert(0, "id", r.id)
            # pixeles con alguna banda saturada se marcan (no se eliminan)
            df["saturado"] = (X[:, 1:] >= 65535).any(1)   # en las bandas usadas
            tablas[m].append(df)
for m, t in tablas.items():
    d = pd.concat(t, ignore_index=True)
    d.to_csv(OUT / f"pixeles_metodo_{m}_10ms.csv.gz", index=False, float_format="%.5f")
    print(m, d.shape, "saturados:", int(d.saturado.sum()))
