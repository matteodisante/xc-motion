#!/bin/bash
# Recompute the numbers and tables of the report from the data, then build report_it.pdf and its English translation report_en.pdf.
# With the disks unplugged, "cd report && latexmk -pdf report_it.tex report_en.tex" builds the PDFs from the numbers already written.
set -e
cd "$(dirname "$0")/.."
for script in report.numbers.clean report.numbers.terrain report.numbers.opening report.numbers.phases report.numbers.motion report.tables.examples report.tables.opening report.tables.phases report.tables.motion; do
    ../xc-lab/common/memguard.sh 2 uv run python -m $script
done
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error report_it.tex report_en.tex
