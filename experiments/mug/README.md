# MUG experiments

Code and per-question results for *Marginal-Utility Gating: Context Engineering by Answer-Movement,
Not Intrinsic Relevance*. The app in the repository root serves the same method; this folder is the
research harness behind the paper's tables and figures.

## Setup

```bash
cd experiments/mug
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./fetch_data.sh                      # MIRAGE (MedQA), PubMedQA PQA-L, MedRAG textbook index
export GITHUB_TOKEN=$(gh auth token) # runs used the GitHub Copilot endpoint; or MUG_LLM_PROVIDER=openai + OPENAI_API_KEY
```

The data files are byte-identical to their public sources: `benchmark.json` from
[MIRAGE](https://github.com/Teddy-XiongGZ/MIRAGE), `ori_pqal.json` from
[PubMedQA](https://github.com/pubmedqa/pubmedqa), and the index rebuilt from
[MedRAG/textbooks](https://huggingface.co/datasets/MedRAG/textbooks).

## Layout

- `research/context_engineering/`: gates (`adaptive.py`, `logit_shift.py`, `grounded.py`), studies
  (`*_study.py`, `poison_sweep*.py`), analyses (`analyze_*.py`) and run scripts (`run_*.sh`).
- `research/context_engineering/results/`: per-question JSONL logs and figures used in the paper.
- `providers/`: small OpenAI-compatible client factory.

## Running

Run modules from this folder, e.g.

```bash
.venv/bin/python -m research.context_engineering.analyze_c2 --seeds 1 2 3      # re-analyse logged results
bash research/context_engineering/run_poison.sh                                 # re-run an experiment
```

Analyses work from the logged results without API access. Re-running experiments calls the models and
will not reproduce logs exactly: provider snapshots are not pinned.
