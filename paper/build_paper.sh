#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
B=output/benchmark_v3
python3 -B -m scripts.build_paper_evidence --only all
python3 -B -m scripts.build_overleaf_tex --pilot output/mosaic_v2/mosi_ten_seed_pilot_de71c22dee64 --tuned output/mosaic_v2_tuned_missmodal/mosi_ten_seed_pilot_de71c22dee64/tuned_missmodal --mhealth output/mosaic_v2/mhealth_cross_task_ten_seeds_a50cfaad159e --overleaf paper
python3 -B -m scripts.build_tuned_missmodal_tex --out paper/generated_missmodal.tex
python3 -B -m scripts.build_benchmark_tex --setting MosiG=$B/bench_mosi_glove_3eda2fe036ad --setting MosiR=$B/bench_mosi_roberta_98cbfe5ea645 --setting MoseiB=$B/bench_mosei_bert_ae003fa06a28 --setting MoseiR=$B/bench_mosei_roberta_2f3355694dbc --setting Mhealth=$B/mhealth_pooled --overleaf paper
python3 -B -m scripts.build_extensions_tex --setting MosiG=$B/bench_mosi_glove_3eda2fe036ad --setting MosiR=$B/bench_mosi_roberta_98cbfe5ea645 --setting MoseiB=$B/bench_mosei_bert_ae003fa06a28 --setting MoseiR=$B/bench_mosei_roberta_2f3355694dbc --setting Mhealth=$B/mhealth_pooled --overleaf paper
python3 -B -m scripts.build_tradeoff_figure --setting MosiG=$B/bench_mosi_glove_3eda2fe036ad --setting MosiR=$B/bench_mosi_roberta_98cbfe5ea645 --setting MoseiB=$B/bench_mosei_bert_ae003fa06a28 --setting MoseiR=$B/bench_mosei_roberta_2f3355694dbc --setting Mhealth=$B/mhealth_pooled --overleaf paper
python3 -B -m scripts.mhealth_anchor_check --folds data/derived --overleaf paper
cd paper
tectonic main.tex
mv main.pdf MOSAIC-Net_paper_named.pdf
tectonic anonymous.tex
mv anonymous.pdf MOSAIC-Net_paper_anonymous.pdf
