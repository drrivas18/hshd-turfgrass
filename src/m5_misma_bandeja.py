"""M5: misma bandeja antes vs despues de contaminar (dia 0), sin efecto de identidad de bandeja.
Exactitud balanceada LDA, 5 particiones, centro de la bandeja."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
ROOT = Path(__file__).resolve().parents[1]   # carpeta del proyecto HSHD_Cesped
out = []
for met in "ABC":
    d = pd.read_csv(ROOT / "data/processed" / f"pixeles_metodo_{met}_10ms.csv.gz")
    d = d[(~d.saturado) & (d.dia == 0) & (d.region == "centro") & (d.agente != "m")]
    B = [c for c in d if c.startswith("R_")]
    for a in "gda":
        s = d[d.agente == a]
        acc = cross_val_score(make_pipeline(StandardScaler(), LDA()), s[B].values, s.estado.values,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="balanced_accuracy").mean()
        out.append(dict(metodo=met, agente=a, M5_pre_vs_post_dia0=round(acc, 3)))
T = pd.DataFrame(out).pivot(index="agente", columns="metodo", values="M5_pre_vs_post_dia0")
print(T); T.to_csv(ROOT / "results/tables" / "comparacion_M5_misma_bandeja.csv")
