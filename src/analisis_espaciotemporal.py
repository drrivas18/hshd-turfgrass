"""Analisis global espacio-temporal de los 31 cubos de 10 ms (metodo A, bloques de 4x4 px).

1) Espacio espectral comun: PCA de todos los pixeles de bandeja juntos (12 bandas estandarizadas).
   Trayectoria de la mediana de cada sesion (antes, d0...d7) por agente, y cargas de cada banda.
2) Espacio fisico x tiempo: indice de dano = angulo espectral (grados) entre cada pixel y la
   firma mediana de la MISMA bandeja antes de contaminar (control: su dia 0). Se resume por
   distancia al centro de la bandeja (zona de aplicacion) y por dia, y se estima el radio del
   frente de dano (umbral = percentil 95 del angulo en el control).
Escala: bandeja exterior de 30 cm; px/cm de cada cubo = ancho detectado de la bandeja / 30.
"""
import sys, csv, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RED = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/interim/reducidos_4x4.npz"
CAT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "docs/catalogo_dataset.csv"
META = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "data/interim/muestras_meta.csv"
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else ROOT / "results"
FIG, TAB = OUT / "figures", OUT / "tables"; FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#555", "ytick.color": "#555", "axes.labelcolor": "#333"})
Z = np.load(RED)
cat = pd.read_csv(CAT); cat = cat[cat.exp_ms == 10].reset_index(drop=True)
meta = {r["id"]: r for r in csv.DictReader(open(META))}
cat["sesion"] = np.where(cat.estado == "pre_contaminacion", "antes", cat.dia.astype(str))
ORDEN = ["antes", "0", "1", "2", "4", "5", "6", "7"]
WL = [557.9, 589.5, 621.1, 652.6, 684.2, 715.8, 747.4, 778.9, 810.5, 842.1, 873.7, 905.3]
COL = {"m": "#257de0", "g": "#f47230", "d": "#00b894", "a": "#d28e05"}
NOM = {"m": "Limpio (control)", "g": "Gasolina", "d": "Thinner", "a": "Aceite de motor"}
rng = np.random.default_rng(0)

# ---------------- datos por cubo ----------------
CUBO = {}
for c in cat.itertuples():
    R = Z[f"R_{c.id}"].astype(np.float32); tray = Z[f"tray_{c.id}"].astype(bool); disco = Z[f"disco_{c.id}"].astype(bool)
    ys, xs = np.nonzero(disco); cy, cx = ys.mean(), xs.mean()
    mt = meta[c.id]; pxcm = (int(mt["bandeja_x1"]) - int(mt["bandeja_x0"]) + 40) / 30 / 4      # px reducidos por cm
    Y, X = np.indices(tray.shape); dist = np.hypot(Y - cy, X - cx) / pxcm
    CUBO[c.id] = dict(R=R, tray=tray, dist=dist, agente=c.agente, sesion=c.sesion, dia=c.dia)

# ---------------- 1) PCA global ----------------
muestras, etiquetas = [], []
for cid, v in CUBO.items():
    ys, xs = np.nonzero(v["tray"]); k = rng.choice(len(ys), size=min(3000, len(ys)), replace=False)
    muestras.append(v["R"][:, ys[k], xs[k]].T); etiquetas += [(cid, v["agente"], v["sesion"])] * len(k)
Xs = np.vstack(muestras); mu, sd = Xs.mean(0), Xs.std(0); Zs = (Xs - mu) / sd
U, S, Vt = np.linalg.svd(Zs - Zs.mean(0), full_matrices=False)
var = S ** 2 / (S ** 2).sum(); P = (Zs - Zs.mean(0)) @ Vt[:3].T
if Vt[0][9] < 0: Vt[0] *= -1; P[:, 0] *= -1                  # PC1 positiva hacia el infrarrojo (cesped vigoroso)
E = pd.DataFrame(etiquetas, columns=["id", "agente", "sesion"]); E["PC1"], E["PC2"], E["PC3"] = P[:, 0], P[:, 1], P[:, 2]
tray_med = E.groupby(["agente", "sesion"])[["PC1", "PC2", "PC3"]].median()
tray_med.round(3).to_csv(TAB / "pca_global_trayectorias.csv")
pd.DataFrame(Vt[:3].T, index=[f"{w:.1f}" for w in WL], columns=["PC1", "PC2", "PC3"]).round(4).to_csv(TAB / "pca_global_cargas.csv")
print("varianza explicada:", (var[:3] * 100).round(1))

fig = plt.figure(figsize=(14, 5.6)); gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1])
for k, (ejes, tit) in enumerate([(("PC1", "PC2"), "PC1 vs PC2"), (("PC1", "PC3"), "PC1 vs PC3")]):
    ax = fig.add_subplot(gs[k])
    for ag in "mgda":
        s = E[E.agente == ag].sample(n=min(4000, (E.agente == ag).sum()), random_state=0)
        ax.scatter(s[ejes[0]], s[ejes[1]], s=2, color=COL[ag], alpha=0.08, lw=0, rasterized=True)
    for ag in "mgda":
        ses = [x for x in ORDEN if (ag, x) in tray_med.index]
        px = [tray_med.loc[(ag, x), ejes[0]] for x in ses]; py = [tray_med.loc[(ag, x), ejes[1]] for x in ses]
        ax.plot(px, py, color=COL[ag], lw=2.2, zorder=3)
        ax.scatter(px, py, s=28, color=COL[ag], edgecolor="white", lw=1.2, zorder=4)
        for x, a_, b_ in zip(ses, px, py):
            if x in ("antes", "0", "1", "2", "7") or (ag == "m" and x == "0"):
                ax.annotate("a" if x == "antes" else f"d{x}", (a_, b_), xytext=(4, 3), textcoords="offset points",
                            fontsize=7, color="#333", zorder=5)
    ax.set_xlabel(f"{ejes[0]} ({var[int(ejes[0][-1]) - 1] * 100:.0f} % de la varianza)")
    ax.set_ylabel(f"{ejes[1]} ({var[int(ejes[1][-1]) - 1] * 100:.0f} %)"); ax.set_title(tit, fontsize=10.5)
    ax.grid(color="#eee")
ax = fig.add_subplot(gs[2])
for i, (pc, c_) in enumerate(zip(["PC1", "PC2", "PC3"], ["#333333", "#9c9c9c", "#9c9c9c"])):
    ax.plot(WL, Vt[i], color=c_, lw=2, ls=["-", "--", ":"][i], marker="o", ms=3, label=f"{pc} ({var[i] * 100:.0f} %)")
ax.axhline(0, color="#bbb", lw=1); ax.set_xlabel("longitud de onda (nm)"); ax.set_ylabel("carga")
ax.set_title("Qué banda pesa en cada componente", fontsize=10.5); ax.legend(frameon=False, fontsize=8); ax.grid(color="#eee")
fig.legend([Line2D([0], [0], color=COL[a], lw=2.2, marker="o") for a in "mgda"], [NOM[a] for a in "mgda"],
           loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.42, 1.04))
fig.suptitle("Espacio espectral común (PCA de todos los píxeles de los 31 cubos): nube de píxeles y trayectoria de la mediana por día",
             y=1.1, fontsize=11.5)
fig.text(0.42, -0.04, "a = misma bandeja antes de contaminar; d0…d7 = días desde la contaminación. Método A, 10 ms, 12 bandas estandarizadas.",
         ha="center", fontsize=8.5, color="#555")
fig.tight_layout(); fig.savefig(FIG / "fig_pca_global_trayectorias.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_pca_global_trayectorias.pdf", dpi=200, bbox_inches="tight"); plt.close(fig)

# ---------------- 2) indice de dano: angulo espectral ----------------
def angulo(R, ref):
    num = np.tensordot(ref, R, axes=(0, 0)); den = np.linalg.norm(R, axis=0) * np.linalg.norm(ref) + 1e-9
    return np.degrees(np.arccos(np.clip(num / den, -1, 1)))
REF = {}
for cid, v in CUBO.items():
    if v["sesion"] == "antes" or (v["agente"] == "m" and v["sesion"] == "0"):
        REF[v["agente"]] = np.median(v["R"][:, v["tray"]], axis=1)
for cid, v in CUBO.items():
    v["ang"] = angulo(v["R"], REF[v["agente"]])
ctrl = np.concatenate([v["ang"][v["tray"]] for v in CUBO.values() if v["agente"] == "m"])
UMBRAL = float(np.percentile(ctrl, 95)); print("umbral de dano (p95 control):", round(UMBRAL, 2), "grados")

# mapas agente x sesion
fig, axs = plt.subplots(4, 8, figsize=(16, 8.6))
for i, ag in enumerate("mgda"):
    for j, s_ in enumerate(ORDEN):
        a = axs[i, j]; a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(False)
        if i == 0: a.set_title("Antes" if s_ == "antes" else f"Día {s_}", fontsize=10)
        if j == 0: a.set_ylabel(NOM[ag], fontsize=9.5)
        cid = [k for k, v in CUBO.items() if v["agente"] == ag and v["sesion"] == s_]
        if not cid: continue
        v = CUBO[cid[0]]; im_ = np.where(v["tray"], v["ang"], np.nan)
        im = a.imshow(im_, cmap="magma_r", vmin=0, vmax=25)
cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01); cb.set_label("índice de daño: ángulo espectral (°)")
fig.suptitle("Índice de daño por píxel: ángulo espectral respecto a la misma bandeja antes de contaminar (0° = sin cambio)", fontsize=12)
fig.savefig(FIG / "fig_mapas_indice_dano.png", dpi=110, bbox_inches="tight")
fig.savefig(FIG / "fig_mapas_indice_dano.pdf", dpi=150, bbox_inches="tight"); plt.close(fig)

# perfil radial: mediana del angulo y fraccion danada por anillo de 0.5 cm
bins = np.arange(0, 14.5, 0.5); cen = (bins[:-1] + bins[1:]) / 2
filas = []
for cid, v in CUBO.items():
    t = v["tray"]; d_ = v["dist"][t]; a_ = v["ang"][t]
    for b0, b1, c0 in zip(bins[:-1], bins[1:], cen):
        sel = (d_ >= b0) & (d_ < b1)
        if sel.sum() < 20: continue
        filas.append(dict(id=cid, agente=v["agente"], sesion=v["sesion"], radio_cm=c0,
                          angulo_mediana=float(np.median(a_[sel])), frac_danada=float((a_[sel] > UMBRAL).mean()), n=int(sel.sum())))
RAD = pd.DataFrame(filas); RAD.round(4).to_csv(TAB / "perfil_radial_dano.csv", index=False)

# diagrama distancia x dia (Hovmoller) + radio del frente
fig, axs = plt.subplots(1, 5, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.25]})
frente = []
for ax, ag in zip(axs[:4], "mgda"):
    ses = [s_ for s_ in ORDEN if ((RAD.agente == ag) & (RAD.sesion == s_)).any()]
    M = np.full((len(cen), len(ses)), np.nan)
    for j, s_ in enumerate(ses):
        r = RAD[(RAD.agente == ag) & (RAD.sesion == s_)].set_index("radio_cm")
        for i, c0 in enumerate(cen):
            if c0 in r.index: M[i, j] = r.loc[c0, "frac_danada"] * 100
        # radio exterior de la zona danada: anillo mas alejado con >50 % de pixeles danados
        ext = [c0 + 0.25 for c0 in cen if c0 in r.index and r.loc[c0, "frac_danada"] > 0.5]
        frente.append(dict(agente=ag, sesion=s_, radio_exterior_50pct_cm=(max(ext) if ext else 0.0),
                           frac_bandeja_danada=float(np.mean(np.concatenate([CUBO[k]["ang"][CUBO[k]["tray"]] > UMBRAL
                                                    for k, v in CUBO.items() if v["agente"] == ag and v["sesion"] == s_])))))
    im = ax.imshow(M, aspect="auto", origin="lower", cmap="Reds", vmin=0, vmax=100,
                   extent=[-0.5, len(ses) - 0.5, bins[0], bins[-1]])
    ax.set_xticks(range(len(ses)), ["a" if s_ == "antes" else f"d{s_}" for s_ in ses], fontsize=8)
    ax.set_title(NOM[ag], fontsize=10.5); ax.set_xlabel("sesión")
axs[0].set_ylabel("distancia al centro de la bandeja (cm)")
cb = fig.colorbar(im, ax=axs[3], fraction=0.05, pad=0.03); cb.set_label("% de píxeles dañados en el anillo")
F = pd.DataFrame(frente); F.round(4).to_csv(TAB / "frente_dano_por_dia.csv", index=False)
ax = axs[4]
for ag in "mgda":
    s = F[(F.agente == ag) & (F.sesion != "antes")]
    x = s.sesion.astype(int).values; y_ = s.frac_bandeja_danada.values * 100
    ax.plot(x, y_, color=COL[ag], lw=2, marker="o", ms=4)
    ax.annotate(NOM[ag].split(" (")[0], (x[-1], y_[-1]), xytext=(5, {"g": -5, "d": 5}.get(ag, 0)),
                textcoords="offset points", va="center", fontsize=8, color="#333")
ax.set_xticks(range(8)); ax.set_xlim(-0.3, 9.3); ax.set_ylim(0, 105); ax.grid(color="#eee")
ax.set_xlabel("días desde la contaminación"); ax.set_ylabel("% de la bandeja dañada"); ax.set_title("Área dañada total", fontsize=10.5)
fig.suptitle(f"Avance espacio-temporal del daño: píxel dañado = ángulo espectral > {UMBRAL:.1f}° (percentil 95 del control)",
             fontsize=11.5, y=1.03)
fig.tight_layout(); fig.savefig(FIG / "fig_espaciotemporal_dano.png", dpi=200, bbox_inches="tight")
fig.savefig(FIG / "fig_espaciotemporal_dano.pdf", bbox_inches="tight"); plt.close(fig)
print(F.round(3).to_string())
