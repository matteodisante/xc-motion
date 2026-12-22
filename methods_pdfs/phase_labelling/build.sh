#!/bin/bash
# Rewrite the tables of the comparisons, the shown code and the figure of the thresholds, then build phase_labelling.pdf.
# The other numbers and tables are those of the report: run report/build.sh first. checks.json is not rewritten: see checks.py.
set -e
cd "$(dirname "$0")/../.."
uv run python -m methods_pdfs.phase_labelling.make > /dev/null
cd methods_pdfs/phase_labelling
latexmk -pdf -interaction=nonstopmode -halt-on-error phase_labelling.tex
