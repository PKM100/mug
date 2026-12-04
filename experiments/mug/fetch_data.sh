#!/bin/bash
# Fetch the public data the MUG experiments use into research/context_engineering/data/.
set -euo pipefail
cd "$(dirname "$0")"
D=research/context_engineering/data
mkdir -p "$D"
curl -fsSL -o "$D/mirage_benchmark.json" https://raw.githubusercontent.com/Teddy-XiongGZ/MIRAGE/main/benchmark.json
curl -fsSL -o "$D/pubmedqa_labeled.json" https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json
# MedRAG textbooks + all-MiniLM-L6-v2 index (~500 MB, 10-30 min on CPU)
python ../../scripts/download_index.py --data-dir "$D"
