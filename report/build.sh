#!/bin/bash
# Recompute the numbers and tables of the report from the data, then build report.pdf.
# With the disks unplugged, "cd report && latexmk -pdf report.tex" builds the PDF from the numbers already written.
set -e
cd "$(dirname "$0")/.."
for script in report.numbers.clean report.numbers.terrain report.tables.examples report.tables.terrain; do
    ../xc-lab/common/memguard.sh 2 uv run python -m $script
done
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex
