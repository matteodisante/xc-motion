#!/bin/bash
# Rewrite the numbers, the shown code and the figure from src/phases, then build phase_labelling.pdf.
# timing.tex and checks.tex are not rewritten: see timing.py and checks.py.
set -e
cd "$(dirname "$0")/../.."
uv run python -m methods_pdfs.phase_labelling.make > /dev/null
cd methods_pdfs/phase_labelling
latexmk -pdf -interaction=nonstopmode -halt-on-error phase_labelling.tex
