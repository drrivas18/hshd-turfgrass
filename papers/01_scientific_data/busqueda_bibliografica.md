# Búsqueda bibliográfica — Artículo 1 (Data Descriptor, Scientific Data)

Fecha de la estrategia: 2026-12-02. Bases: **Scopus** (principal), **Web of Science**, **IEEE Xplore** y **Google Scholar** (solo para completar).
Periodo sugerido: **2010–2026**. Los clásicos (Rouse 1974, Horler 1983, Gitelson 1994, Smith 2004) ya están en `refs.bib`.
Tipo de documento: artículo y revisión (en IEEE, también congresos).

El objetivo de la búsqueda **no** es una revisión exhaustiva: un Data Descriptor suele tener entre 30 y 50 referencias. Hay que demostrar tres cosas:
1. el problema (derrames de hidrocarburos en suelo con vegetación) es relevante;
2. la respuesta espectral de la vegetación al estrés por hidrocarburos está documentada;
3. **no existe** un dataset abierto equivalente (este es el punto que más miran los revisores; ver bloque B).

---

## Bloque A — Hidrocarburos y respuesta espectral de la vegetación (núcleo)

**Scopus**
```
TITLE-ABS-KEY ( ( hyperspectral OR "imaging spectroscopy" OR "spectral reflectance" OR "red edge" )
  AND ( hydrocarbon* OR petroleum OR "crude oil" OR "oil spill*" OR "oil contamina*" OR "fuel spill*" OR "oil pollut*" )
  AND ( vegetation OR plant* OR grass* OR turf* OR crop* OR canopy OR leaf OR leaves ) )
  AND PUBYEAR > 2009
  AND ( LIMIT-TO ( DOCTYPE , "ar" ) OR LIMIT-TO ( DOCTYPE , "re" ) )
```

**Web of Science**
```
TS=((hyperspectral OR "imaging spectroscopy" OR "spectral reflectance" OR "red edge")
 AND (hydrocarbon* OR petroleum OR "crude oil" OR "oil spill*" OR "oil contamina*" OR "fuel spill*" OR "oil pollut*")
 AND (vegetation OR plant* OR grass* OR turf* OR crop* OR canopy OR leaf OR leaves))
```
Filtros: 2010–2026; Article o Review.

Para qué sirve: Background & Summary (párrafos 1–2) y la discusión de la respuesta esperada en Technical Validation.

---

## Bloque B — Datasets abiertos (demostrar la brecha)

**B1. Datasets hiperespectrales de estrés o contaminación (Scopus)**
```
TITLE-ABS-KEY ( ( hyperspectral OR multispectral ) AND ( dataset OR "data set" OR database OR benchmark OR "data descriptor" )
  AND ( contamina* OR pollut* OR spill* OR hydrocarbon* OR "plant stress" OR "vegetation stress" ) )
  AND PUBYEAR > 2014
```

**B2. Data Descriptors hiperespectrales ya publicados en la revista (para el formato y para citarlos)**
```
SRCTITLE ( "Scientific Data" ) AND TITLE-ABS-KEY ( hyperspectral OR "imaging spectroscopy" OR "spectral library" )
```
Revisa también *Data in Brief* y *Earth System Science Data*:
```
SRCTITLE ( "Data in Brief" OR "Earth System Science Data" ) AND TITLE-ABS-KEY ( hyperspectral AND ( vegetation OR plant* OR soil ) )
```

**B3. Bibliotecas espectrales de hidrocarburos (Scopus)**
```
TITLE-ABS-KEY ( "spectral library" OR "spectral signature*" ) AND TITLE-ABS-KEY ( hydrocarbon* OR "crude oil" OR petroleum OR "motor oil" OR "lubricating oil" OR gasoline OR diesel )
```

**Fuera de las bases:** busca "hyperspectral oil" y "hydrocarbon" en Zenodo, figshare, IEEE DataPort, Mendeley Data y Kaggle. Si nada coincide en (i) contaminación controlada, (ii) control y estado previo, (iii) serie diaria y (iv) varias exposiciones, el texto actual del Background se sostiene. Si aparece algo parecido, hay que citarlo y explicar la diferencia.

---

## Bloque C — Contaminantes específicos sobre césped o pastos

**C1. Combustibles y solventes (gasolina, thinner) — Scopus**
```
TITLE-ABS-KEY ( ( gasoline OR petrol OR "paint thinner" OR thinner OR toluene OR xylene OR "BTEX" OR "volatile organic solvent*" OR diesel )
  AND ( turfgrass OR turf OR lawn OR grass* OR "Lolium" OR "Festuca" OR "Poa" OR "Cynodon" )
  AND ( phytotoxic* OR injury OR damage OR stress OR chlorophyll OR senescence OR reflectance ) )
```

**C2. Aceite de motor (usado) — Scopus**
```
TITLE-ABS-KEY ( ( "motor oil" OR "engine oil" OR "used lubricating oil" OR "waste oil" OR "spent oil" OR "lubricating oil" )
  AND ( plant* OR grass* OR turf* OR soil OR vegetation )
  AND ( toxicity OR phytotoxic* OR growth OR chlorophyll OR reflectance OR remediation ) )
```

Para qué sirve: justificar por qué la gasolina y el thinner (volátiles) dañan y luego se evaporan, mientras el aceite forma una película persistente (Methods y Technical Validation). Cambia el género (`Lolium`, `Festuca`, etc.) según la especie de césped que confirmes.

---

## Bloque D — Calibración radiométrica con referencia saturada y cámaras Fabry–Pérot

**Scopus**
```
TITLE-ABS-KEY ( ( "reflectance calibration" OR "radiometric calibration" OR "empirical line" OR "flat field" OR "white reference" OR "reference panel" )
  AND ( hyperspectral OR "Fabry-Perot" OR "Fabry–Pérot" OR "snapshot" OR "frame camera" )
  AND ( saturat* OR "dynamic range" OR "exposure time" OR "integration time" OR "secondary reference" OR "dark current" ) )
```

**Cámara Senop / Rikola (para describir el sensor)**
```
TITLE-ABS-KEY ( Senop OR Rikola OR "HSC-2" OR "Fabry-Perot interferometer" ) AND TITLE-ABS-KEY ( hyperspectral AND camera )
```
**IEEE Xplore:** `("Fabry-Perot" AND hyperspectral AND (calibration OR "exposure time"))`

Para qué sirve: respaldar el método A, la falta de referencia oscura y la elección de la exposición. Guarda lo más profundo para el artículo 6 (calibración, Sensors), para no repetir material.

---

## Bloque E — Detección temprana y series temporales de estrés

**Scopus**
```
TITLE-ABS-KEY ( hyperspectral AND ( "time series" OR "temporal" OR "early detection" OR "pre-symptomatic" OR "daily" )
  AND ( "plant stress" OR "vegetation stress" OR contamina* OR "abiotic stress" ) AND ( vegetation OR plant* OR grass* OR crop* ) )
  AND PUBYEAR > 2014
```

---

## Bloque F — Aprendizaje automático sobre contaminación (solo contexto)

En el Data Descriptor basta con 3–5 referencias. Lo demás se usa en el artículo 2.
```
TITLE-ABS-KEY ( hyperspectral AND ( "deep learning" OR "convolutional neural network" OR "machine learning" OR "random forest" )
  AND ( hydrocarbon* OR "oil spill*" OR "oil contamina*" OR petroleum ) )
  AND PUBYEAR > 2018
```

---

## Cómo procesar los resultados

1. Exporta cada bloque desde Scopus en **BibTeX** con resumen y palabras clave.
2. Filtra por título y resumen. Quédate con:
   - unas 8–12 referencias del bloque A;
   - todo dataset relevante de B;
   - 3–5 de cada bloque entre C y E;
   - 3–5 de F.
3. **Bola de nieve:** en Scopus, revisa las citas hacia adelante ("Cited by") de Arellano et al. 2015 y de Smith et al. 2004, que son los dos trabajos más cercanos.
4. Pega las entradas elegidas en `refs.bib` y cítalas en `main.tex` con `\cite{clave}`.
5. Antes de enviar, verifica los DOI de **todas** las referencias, incluidas las que ya están en `refs.bib`, y confirma las tres entradas marcadas como VERIFICAR (dataset v2, ICTIS 2025 y ajuste de blanco).

**Registro sugerido para el material suplementario:** anota la fecha de ejecución y el número de resultados de cada cadena en Scopus y WoS:

| Bloque | Fecha | Scopus (n) | WoS (n) | Seleccionados |
|---|---|---|---|---|
| A | | | | |
| B1 | | | | |
| B2 | | | | |
| B3 | | | | |
| C1 | | | | |
| C2 | | | | |
| D | | | | |
| E | | | | |
| F | | | | |
