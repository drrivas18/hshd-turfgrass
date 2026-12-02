"""Arma el paquete de publicacion (Zenodo) en release/HSHD_v2/ con nombres y columnas en ingles.

Pasos (se pueden correr por separado, cada uno omite lo que ya existe):
  python3 src/preparar_release.py tablas      metadatos y tablas CSV en ingles + README + LICENSE
  python3 src/preparar_release.py reducidos   reduced_4x4.zip (claves en ingles)
  python3 src/preparar_release.py pixeles     pixel_tables.zip
  python3 src/preparar_release.py envi        reflectance/indices/masks_10ms_envi.zip (requiere exportar_envi.py)
  python3 src/preparar_release.py raw m|g|d|a raw_<tratamiento>.zip (cubos ENVI originales, sin cambios)
  python3 src/preparar_release.py checksums   checksums_md5.txt de todos los archivos del paquete
Zenodo admite hasta 100 archivos y 50 GB por registro: el paquete final tiene ~20 archivos y ~6 GB.
"""
import sys, io, zipfile, hashlib, numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INT = ROOT / "data/interim"; RAW = ROOT / "data/raw/ImgOriginal"
OUT = ROOT / "release/HSHD_v2"; OUT.mkdir(parents=True, exist_ok=True)
EN = {"m": "control", "g": "gasoline", "d": "thinner", "a": "motor_oil"}
ESTADO = {"control": "control", "pre_contaminacion": "pre_contamination", "contaminado": "contaminated"}
paso = sys.argv[1] if len(sys.argv) > 1 else "tablas"


def tablas():
    c = pd.read_csv(ROOT / "docs/catalogo_dataset.csv")
    pd.DataFrame({"cube_id": c.id, "treatment": c.agente.map(EN), "day": c.dia, "date": c.fecha,
                  "session_of_day": c.sesion_del_dia, "state": c.estado.map(ESTADO), "time_utc": c.hora_utc,
                  "exposure_ms": c.exp_ms, "raw_file": c.archivo_dat,
                  "raw_zip": c.agente.map(lambda a: f"raw_{EN[a]}.zip")}).to_csv(OUT / "catalogue.csv", index=False)
    q = pd.read_csv(ROOT / "results/tables/qc_saturacion.csv")
    q.rename(columns={"id": "cube_id", "exp_ms": "exposure_ms", "wl_nm": "wavelength_nm",
                      "pan_y0": "panel_row0", "pan_y1": "panel_row1", "pan_x0": "panel_col0", "pan_x1": "panel_col1",
                      "pan_cy": "panel_center_row", "pan_cx": "panel_center_col", "pan_media": "panel_mean_dn",
                      "pan_std": "panel_std_dn", "pan_frac_sat": "panel_saturated_fraction",
                      "cesped_mediana": "grass_median_dn", "cesped_frac_sat": "grass_saturated_fraction",
                      "ganancia": "header_gain"}).assign(
        band_526_anomalous=lambda d: d.cube_id.isin(anomalos(q))).to_csv(OUT / "qc_saturation.csv", index=False)
    m = pd.read_csv(INT / "muestras_meta.csv")
    m.rename(columns={"id": "cube_id", "exp_ms": "exposure_ms", "acq": "acquisition_time_utc",
                      "bandeja_y0": "tray_row0", "bandeja_y1": "tray_row1", "bandeja_x0": "tray_col0",
                      "bandeja_x1": "tray_col1", "bandeja_cy": "tray_center_row", "bandeja_cx": "tray_center_col",
                      "panel_cy": "panel_center_row", "panel_cx": "panel_center_col",
                      "n_px_borde": "rim_pixels"}).to_csv(OUT / "regions.csv", index=False)
    f = pd.read_csv(INT / "forma_borde_control.csv")
    f.rename(columns={"dia": "day", "control": "control_cube", "negra": "black_rim_cube",
                      "rho_m_ref": "terracotta_rim_reflectance_779_842", "rho_k_ref": "black_rim_reflectance_779_842",
                      "error_nir_max": "max_relative_error_nir"}).replace({"day": {"mediana": "median"}}).to_csv(
        OUT / "rim_shape_control.csv", index=False)
    a = pd.read_csv(ROOT / "results/tables/area_afectada.csv")
    pd.DataFrame({"cube_id": a.id, "treatment": a.agente.map(EN), "state": a.estado.map(ESTADO), "day": a.dia,
                  "masked_area_percent": a.area_afectada_pct, "median_tray_ndvi": a.ndvi_mediana_bandeja}).to_csv(
        OUT / "masked_area.csv", index=False)
    s = pd.read_csv(ROOT / "results/tables/firmas_por_exposicion.csv")
    s.rename(columns={"agente": "treatment", "estado": "state", "dia": "day", "exp": "exposure_ms"}).replace(
        {"treatment": EN, "state": ESTADO}).to_csv(OUT / "median_spectra_by_exposure.csv", index=False)
    print("tablas ok")


def anomalos(q):
    p = q[q.exp_ms == 10].pivot_table(index="id", columns="wl_nm", values="cesped_mediana")
    return list(p.index[(p[526.3] / p[557.9]) > 1.5])


def reducidos():
    dst = OUT / "reduced_4x4.zip"
    if dst.exists(): return
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zf:
        for nom, e in (("reducidos_4x4.npz", 10), ("reducidos_4x4_15ms.npz", 15), ("reducidos_4x4_20ms.npz", 20)):
            z = np.load(INT / nom); new = {}
            for k in z.files:
                pre, cid = k.rsplit("_", 1)
                pre = {"R": "reflectance", "mask": "damaged_mask", "tray": "tray_interior", "disco": "application_zone",
                       "sesion_10ms": "session_10ms_cube"}[pre]
                new[f"{pre}_{cid}"] = z[k]
            buf = io.BytesIO(); np.savez_compressed(buf, **new)
            zf.writestr(f"reduced_4x4_{e}ms.npz", buf.getvalue())
    print("reducidos ok")


def pixeles():
    dst = OUT / "pixel_tables.zip"
    if dst.exists(): return
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zf:
        for m, nom in (("A", "methodA_reflectance"), ("B", "methodB_nir_reflectance"), ("C", "methodC_snv")):
            d = pd.read_csv(ROOT / f"data/processed/pixeles_metodo_{m}_10ms.csv.gz")
            d = d.rename(columns={"id": "cube_id", "agente": "treatment", "estado": "state", "dia": "day",
                                  "y": "row", "x": "col", "saturado": "saturated"})
            d.columns = [c.replace("R_", "b_") if c.startswith("R_") else c for c in d.columns]
            d = d.replace({"treatment": EN, "state": ESTADO, "region": {"centro": "application_zone", "esquinas": "corners"}})
            zf.writestr(f"pixels_{nom}_10ms.csv.gz", _gz(d.to_csv(index=False)))
    print("pixeles ok")


def _gz(txt):
    import gzip
    return gzip.compress(txt.encode(), compresslevel=6)


def envi():
    for sub in ("reflectance_10ms", "indices_10ms", "masks_10ms"):
        dst = OUT / f"{sub}_envi.zip"
        if dst.exists(): continue
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for f in sorted((OUT / sub).glob("*")):
                zf.write(f, f"{sub}/{f.name}")
        print(sub, "ok", flush=True)


def raw(ag, presupuesto_s=150):
    """Zip reanudable: agrega archivos hasta agotar el tiempo y cierra el zip; la siguiente llamada continua."""
    import time
    dst = OUT / f"raw_{EN[ag]}.zip"
    tmp = dst.with_suffix(".zip.part")
    if dst.exists(): print(dst.name, "ya existe"); return
    archivos = sorted(RAW.glob(f"{ag}*.*"))
    hechos = set()
    if tmp.exists():
        try:
            with zipfile.ZipFile(tmp) as zf: hechos = set(zf.namelist())
            modo = "a"
        except zipfile.BadZipFile:
            modo = "w"
    else:
        modo = "w"
    t0 = time.time()
    with zipfile.ZipFile(tmp, modo, zipfile.ZIP_STORED) as zf:
        for f in archivos:
            if f"raw/{f.name}" in hechos: continue
            if time.time() - t0 > presupuesto_s: break
            zf.write(f, f"raw/{f.name}"); hechos.add(f"raw/{f.name}")
    faltan = len(archivos) - len(hechos)
    if faltan == 0:
        tmp.rename(dst); print(dst.name, "completo")
    else:
        print(dst.name, "parcial:", len(hechos), "de", len(archivos))


def checksums():
    filas = []
    for f in sorted(OUT.glob("*")):
        if f.is_file() and f.name != "checksums_md5.txt" and not f.name.endswith(".part"):
            h = hashlib.md5()
            with open(f, "rb") as fh:
                for blk in iter(lambda: fh.read(1 << 24), b""): h.update(blk)
            filas.append(f"{h.hexdigest()}  {f.name}")
    (OUT / "checksums_md5.txt").write_text("\n".join(filas) + "\n"); print(len(filas), "archivos")


if paso == "raw": raw(sys.argv[2])
else: globals()[paso]()
