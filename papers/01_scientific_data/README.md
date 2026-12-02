# Artículo 1 — Data Descriptor para *Scientific Data*

```
papers/01_scientific_data/
├── main.tex                    manuscrito (inglés); las marcas rojas [ ... ] son datos que hay que confirmar
├── refs.bib                    bibliografía (agregar aquí lo que salga de la búsqueda)
├── busqueda_bibliografica.md   cadenas de búsqueda para Scopus, WoS e IEEE
├── figures/                    fig1…fig6 en PDF y PNG (en inglés)
└── scripts/
    ├── figuras_sd.py           regenera las 6 figuras desde los productos de src/
    └── standalone.sh           genera main_standalone.tex con la bibliografía embebida (versión revisada)
```

## Compilar
```
cd papers/01_scientific_data
latexmk -pdf main.tex
```
También funciona en Overleaf: sube la carpeta completa.

## Regenerar las figuras
Desde la raíz del proyecto:
```
python3 papers/01_scientific_data/scripts/figuras_sd.py        # todas
python3 papers/01_scientific_data/scripts/figuras_sd.py 3 5    # solo la 3 y la 5
```

## Requisitos de la revista (guía vigente, consultada el 2026-12-02)
- Título de 110 caracteres como máximo, sin dos puntos ni paréntesis. El actual tiene 103.
- Resumen de 170 palabras como máximo, sin URL. El actual tiene unas 167.
- Hasta 8 figuras (hay 6) y hasta 10 tablas (hay 3).
- Primera ronda: basta un PDF. Revisión: un solo `.tex` con la bibliografía embebida (usar `scripts/standalone.sh`), sin enlaces internos.
- Para la primera ronda, los datos deben poder descargarse de forma anónima. IEEE DataPort suele pedir una cuenta para descargar (hay que confirmarlo), por eso se propone un depósito nuevo en Zenodo o figshare.
