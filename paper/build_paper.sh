#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
python3 -B -m scripts.build_paper_evidence --only all
cd paper
tectonic main.tex
mv main.pdf MOSAIC-Net_paper_named.pdf
tectonic anonymous.tex
mv anonymous.pdf MOSAIC-Net_paper_anonymous.pdf
