#!/usr/bin/env bash
# Genera main_standalone.tex: un unico .tex con la bibliografia embebida (requisito de Scientific Data
# para la version revisada: sin .bib, .bbl ni dependencias de estilo).
# Uso: cd papers/01_scientific_data && bash scripts/standalone.sh
set -euo pipefail
latexmk -pdf -interaction=nonstopmode -quiet main.tex >/dev/null
python3 - <<'EOF'
import re
tex = open("main.tex", encoding="utf-8").read()
bbl = open("main.bbl", encoding="utf-8").read()
tex = re.sub(r"\\bibliographystyle\{[^}]*\}\s*\\bibliography\{[^}]*\}", lambda m: bbl, tex)
tex = tex.replace("\\verificartrue", "\\verificarfalse")
open("main_standalone.tex", "w", encoding="utf-8").write(tex)
print("main_standalone.tex listo")
EOF
