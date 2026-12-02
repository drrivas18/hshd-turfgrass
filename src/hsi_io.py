"""Lectura de cubos Senop HSC-2 (ENVI, BSQ, uint16 big-endian, 20 x 1024 x 1024)."""
import numpy as np, re
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "ImgOriginal"
WL_FILE = [1000.0,400.0,431.6,463.2,494.7,526.3,557.9,589.5,621.1,652.6,
           684.2,715.8,747.4,778.9,810.5,842.1,873.7,905.3,936.8,968.4]
VALID = list(range(5, 18))                 # 13 bandas calibradas, 526-905 nm (ya en orden creciente)
WL = np.array([WL_FILE[b] for b in VALID])
SAT = 65535

def memmap(cid, raw=RAW):
    return np.memmap(raw / f"{cid}.dat", dtype=">u2", mode="r", shape=(20, 1024, 1024))

def header(cid, raw=RAW):
    t = (raw / f"{cid}.hdr").read_text(errors="ignore").replace("\r", "")
    get = lambda k: re.search(rf"{k} = \{{([^}}]*)", t).group(1)
    gain = np.array([float(x) for x in get("data gain values").split(",")])[VALID]
    exp = float(get("senop integration time").split(",")[0])
    acq = re.search(r"acquisition time = (\S+)", t).group(1)
    return dict(gain=gain, exp_ms=exp, acq=acq)

def cube(cid, raw=RAW):
    """Devuelve las 13 bandas validas como float32 (13, 1024, 1024)."""
    return np.asarray(memmap(cid, raw)[VALID], dtype=np.float32)
