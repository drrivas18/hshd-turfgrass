# hshd-turfgrass

Code for **HSHD v2**, a dataset of hyperspectral images of turfgrass contaminated with gasoline, paint thinner and motor oil. The code reads and screens the cubes, calibrates them, computes indices and masks, prepares the release, and produces the figures of the data descriptor.

- **Data (CC BY 4.0):** https://doi.org/10.5281/zenodo.24758946
- **Original raw release:** https://doi.org/10.21227/4etm-h961 (IEEE DataPort)
- **Data descriptor:** *citation to be added on publication*

## Install

```bash
git clone https://github.com/drrivas18/hshd-turfgrass.git
cd hshd-turfgrass
python3 -m pip install -r requirements.txt     # Python 3.10 or later
```

## Get the data

Download the record from Zenodo. Then unzip the four `raw_*.zip` files into `data/raw/ImgOriginal/`:

```bash
mkdir -p data/raw
for z in raw_control.zip raw_gasoline.zip raw_thinner.zip raw_motor_oil.zip; do unzip -q "$z" -d data/raw; done
mv data/raw/raw data/raw/ImgOriginal
```

The scripts read the cube catalogue from `docs/catalogo_dataset.csv` (included here). It holds the same information as `catalogue.csv` in the Zenodo record.

## Pipeline

Run the scripts from the repository root, in this order. Each one writes to `data/interim`, `data/processed` or `results`.

| Step | Script | Output |
|---|---|---|
| 1 | `src/qc_saturacion.py` | panel detection and saturation per cube and band (`results/tables/qc_saturacion.csv`) |
| 2 | `src/extraer_muestras.py` | tray detection; sampled pixels of tray, rim and panel (`data/interim/muestras/`) |
| 3 | `src/forma_borde_control.py` | spectral shape of the terracotta rim of the control tray |
| 4 | `src/construir_datasets.py` | pixel tables in three calibrations (`data/processed/`) |
| 5 | `src/calibrar_cubos.py 10.0` | method-A reflectance of each 10 ms cube |
| 6 | `src/mapas_indices.py`, `src/mascaras_auto.py` | NDVI/NDRE maps and masks of the damaged area |
| 7 | `src/reducir_cubos.py`, `src/calibrar_exposiciones.py 15.0 20.0` | 4 × 4-binned cubes for 10, 15 and 20 ms |
| 8 | `src/exportar_envi.py`, `src/preparar_release.py` | ENVI export and the Zenodo package |
| 9 | `papers/01_scientific_data/scripts/figuras_sd.py` | figures of the data descriptor |
| 10 | `src/calibrar_metodoD.py` | rim-free calibration D of the 10 ms cubes (`data/interim/reducidos_4x4_metodoD.npz`, `data/processed/pixeles_metodo_D_10ms.csv.gz`) |

`src/calibracion.py` holds the three calibrations (A: panel in the NIR plus tray rim in the visible; B: NIR only; C: SNV). `src/calibrar_metodoD.py` adds calibration D, which does not use the tray rims: the visible bands are scaled by the panel level in the NIR (810–905 nm) of each cube and by one constant per band common to all cubes, so that the near-infrared is identical to method A. `src/hsi_io.py` reads the ENVI cubes. The other scripts in `src/` (models, band selection, exposure analysis) and `notebooks/CNN_HSHD_Colab.ipynb` are exploratory analyses that build on these products.

Comments and variable names are in Spanish.

## Licence

The code is released under the MIT licence (see `LICENSE`). The data are released under CC BY 4.0 (see the Zenodo record).
