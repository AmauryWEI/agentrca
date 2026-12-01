<div align="center">

# AgentRCA

### Agentic Root Cause Analysis through Evidence-Grounded Reasoning without Fault Samples

[Amaury Wei](https://scholar.google.com/citations?user=mSvGsL0AAAAJ), [Olga Fink](https://scholar.google.com/citations?user=eAcIoUgAAAAJ)

IMOS laboratory, EPFL (Switzerland)

<a href="https://www.epfl.ch/labs/imos/"><img src="assets/imos_logo.png" alt="IMOS laboratory" height="48"></a>
&nbsp;&nbsp;&nbsp;&nbsp;
<a href="https://www.epfl.ch/"><img src="assets/epfl_logo.svg" alt="EPFL" height="48"></a>

[![arXiv](https://img.shields.io/badge/arXiv-2607.22385-b31b1b.svg)](https://arxiv.org/abs/2607.22385)
[![Project page](https://img.shields.io/badge/Project-Page-1f6feb.svg)](https://amaurywei.github.io/agentrca/)

</div>

Official code of the paper. It reproduces the experiments on the PRONTO and Tennessee Eastman
Process (TEP) benchmarks: the AgentRCA agent and its diagnostic tools, the digital-twin
autoencoder, the supervised baselines, and the agent configurations of the reported
experiments.

## Installation

Requires Python >= 3.11 and [uv](https://docs.astral.sh/uv/).

```zsh
uv sync
```

This installs the `agentic_rca` package with its development dependencies (`pyreadr` to read
the raw TEP files, `lightgbm` for the LightGBM baseline).

## Data

### PRONTO

The three PRONTO recordings used in the paper are included under `data/PRONTO/`
(`Testday{2,3,4}_merged.csv`, from the
[official Zenodo record](https://doi.org/10.5281/zenodo.1341583), folder
`Pre-process Data/Aligned and labelled alaram and process data/`).
They are redistributed under the dataset's
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license; please also cite the dataset
(Stief et al., *Journal of Process Control*, 2019) when you use them.
`data/PRONTO/technical_report.md` is the dataset's technical report with the ground-truth fault
labels removed (technical-documentation experiments and direct LLM baseline).

### TEP

1. Download the dataset from the
   [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/6C3JR1)
   and place the four `.RData` files in `data/TEP/`:
   ```
   data/TEP/
   ├── TEP_FaultFree_Testing.RData
   ├── TEP_FaultFree_Training.RData
   ├── TEP_Faulty_Testing.RData
   └── TEP_Faulty_Training.RData
   ```
2. Build the windowed artifacts (20-sample windows, stride 20):
   ```zsh
   uv run preprocess-tep --window-size 20 --window-stride 20
   ```
   This writes `data/TEP/preprocessed/w20_s20/{windows.h5,metadata.parquet}`.

`data/TEP/technical_report.md` is the document compiled from the original TEP process 
description.

## LLM endpoint and API key

Every agent configuration names an OpenAI-compatible endpoint (`endpoint_url`), a model
(`model`) and an API key (`api_key`):

- If `api_key` is written like an environment-variable name (e.g. `RCP_API_KEY`,
  `OPENAI_API_KEY`), the key is read from that variable. `run-rca`, `run-rca-batch` and
  `run-evidence-swap` stop immediately with an error if the variable is not set.
- Any other value (e.g. `ollama` for a local server) is sent as the key itself.

| Model in the paper | Configurations | Endpoint in the configuration |
|---|---|---|
| DeepSeek-V4.1-Flash (default) | all except `*_vllm.yaml` and `*_openai.yaml` | `https://inference.rcp.epfl.ch/v1/` (institutional, `RCP_API_KEY`) |
| GPT-5.6 Luna / GPT-5.6 Terra | `ablations_model/*_openai.yaml` | `https://api.openai.com/v1/` (`OPENAI_API_KEY`) |
| Qwen3-30B-A3B-Thinking-2507 | `*_vllm.yaml` | local vLLM server, `http://localhost:11434/v1` |

The institutional endpoint is not publicly accessible. To use DeepSeek-V4.1-Flash through
another OpenAI-compatible provider, change `endpoint_url`, `api_key` and, if the provider
names the model differently, `model` (or pass `--model`). The `*_openai.yaml` configurations
are shipped with `gpt-5.6-luna`; pass `--model gpt-5.6-terra` for the second GPT model.

For Qwen, the paper's runs served the model with vLLM on one GPU as follows:

```zsh
vllm serve Qwen/Qwen3-30B-A3B-Thinking-2507 --host 0.0.0.0 --port 11434 --dtype auto \
  --gpu-memory-utilization 0.9 --max-model-len 131072 --max-num-batched-tokens 4096 \
  --max-num-seqs 16 --generation-config vllm --reasoning-parser qwen3 \
  --structured-outputs-config.backend xgrammar --enable-auto-tool-choice \
  --tool-call-parser hermes --enable-prefix-caching
```

## Digital twin

The trained Conv1D autoencoders used by the residual tool are included in
`agentic_rca/checkpoints/` (`Conv1DAutoencoder_PRONTO.pth`, `Conv1DAutoencoder_TEP.pth`).
They are trained on normal-operation windows only. To retrain them:

```zsh
uv run python -m agentic_rca.scripts.train_autoencoder --dataset PRONTO --model cnn --save
uv run python -m agentic_rca.scripts.train_autoencoder --dataset TEP --model cnn --save
```

`--save` overwrites the shipped checkpoints. The regime-specific statistics and correlation
references are computed from the normal training windows when an agent starts.

## Running all experiments

`run_all_experiments.sh` runs every experiment in a row, once per agent configuration. It runs
the main experiments first (AgentRCA, the direct LLM baseline, and the supervised baselines
over five seeds and all training-set sizes), then the ablations (evidence sources, evidence
swap, language model, reasoning protocol, engineering knowledge, technical documentation, and
the supplementary experiment with all known TEP faults).

```zsh
export RCP_API_KEY=<your key>       # DeepSeek-V4.1-Flash
export OPENAI_API_KEY=<your key>    # GPT-5.6 Luna and Terra (optional)
# Qwen3-30B (optional): start the vLLM server shown above first
bash run_all_experiments.sh
```

- Runs whose endpoint cannot be used (API key not set, local server not reachable) are skipped,
  and the other runs still go ahead. Skipped and failed runs are listed at the end.
- The script can be restarted at any time: completed steps are not run again.
- Options (environment variables):
  - `WORKERS` (default 5)
  - `LOG_DIR` (default `logs`)
  - `STAGES` (default `"main ablations"`)
  - `DRY_RUN=1` only prints the commands.
- The evidence swap uses the windows that the single main run diagnosed correctly. The paper used
  the windows diagnosed correctly in all three of its main runs.

## Running AgentRCA

Evaluate a configuration on its evaluation set (the windows, candidate labels and sampling are
fixed by the configuration):

```zsh
export RCP_API_KEY=<your key>
uv run run-rca-batch agentic_rca/configs/zeroshot/pronto_hypothesis.yaml --workers 5 \
  --log-file logs/pronto_hypothesis_deepseek41_run0.log
```

Each run writes a text log and a `<log>_windows.csv` file with one row per evaluated window.
Use a different `--log-file` for each repeated run. `uv run run-rca <config>` diagnoses a
single window.

## Experiments and configurations

All configurations are in `agentic_rca/configs/zeroshot/`.

| Paper section | Configurations |
|---|---|
| Main results (PRONTO, TEP) | `pronto_hypothesis.yaml`, `tep-nogroup_hypothesis.yaml` |
| Direct LLM baseline | `ablations_strategy/{pronto,tep-nogroup}_naive.yaml` |
| Evidence ablation | `ablations_evidence/pronto_{noae,noregime,nostats}.yaml`, `ablations_evidence/tep-nogroup_{noae,nostats,notemporal}.yaml` |
| Evidence swap | see below |
| Language model | `ablations_model/{pronto,tep-nogroup}_hypothesis_{openai,vllm}.yaml` |
| Reasoning protocol | `ablations_strategy/{pronto,tep-nogroup}_{react,nostructure,singlepass}[_vllm].yaml` |
| Prompt content | `ablations_knowledge/{pronto,tep-nogroup}_{noguidance,errorguided}.yaml` |
| Technical documentation | `ablations_knowledge/{pronto,tep-nogroup}_report_{rcp,vllm}.yaml` |
| All known TEP faults (Supplementary Material) | `ablations_data/tep-nogroup-known_hypothesis.yaml` |

### Evidence swap

The evidence swap replaces the output of one tool by that tool's output for another window,
for the windows diagnosed correctly in every run of the main configuration. It therefore needs
the logs of the main runs first:

```zsh
for run in 0 1 2; do
  uv run run-rca-batch agentic_rca/configs/zeroshot/pronto_hypothesis.yaml --log-file logs/pronto_hypothesis_deepseek41_run${run}.log
  uv run run-rca-batch agentic_rca/configs/zeroshot/tep-nogroup_hypothesis.yaml --log-file logs/tep_hypothesis_deepseek41_run${run}.log
done
bash jobs/run_evidence_swap.sh
```

`jobs/run_evidence_swap.sh` runs the three conditions (control and swap of the statistics
tool, swap of the residual tool) on both datasets. `DRY_RUN=1` only prints the selected
windows and donors.

## Supervised baselines

Three supervised baselines are trained on labelled windows and evaluated on exactly the
windows `run-rca-batch` gives the agent for a configuration (same candidate labels,
exclusions and sampling). They need no API key.

| Command | Model |
|---|---|
| `uv run train-lightgbm` | LightGBM on statistical and temporal window features |
| `uv run train-minirocket` | MiniRocket features + `RidgeClassifierCV` |
| `uv run train-ae-classifier` | Conv1D autoencoder with a classification head |

All three take `--dataset PRONTO|TEP` and `--agent-config <yaml>` (default: the main
configuration of the dataset). `--seed` only changes the training subset and the model
initialisation, never the evaluation set.

```zsh
# Full training set, 5 seeds
uv run train-lightgbm --dataset PRONTO --repeats 5
# Training-set size sensitivity (PRONTO: windows per class; TEP: windows in total; 0 = all)
uv run train-lightgbm --dataset TEP --run-sensitivity
uv run train-minirocket --dataset PRONTO --run-sensitivity
uv run train-ae-classifier --dataset TEP --run-sensitivity --train-sizes 10,25,50,200,1000,5000,10000,0
```

Outputs go to `results/baselines/<method>_<dataset>_<agent-config>/`.

## Repository structure

```
agentic_rca/
├── agent/        # agent runtime and reasoning protocols
├── tools/        # deterministic diagnostic tools
├── data/         # PRONTO and TEP window datasets and evaluation-set sampling
├── models/       # digital-twin autoencoder
├── baselines/    # shared code of the supervised baselines
├── scripts/      # entry points
├── checkpoints/  # trained digital-twin autoencoders
└── configs/      # agent configurations of the experiments
```

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE): it may be used,
modified and shared for any noncommercial purpose. The PRONTO recordings in `data/PRONTO/` are
licensed separately under CC BY 4.0 by their authors (see [Data](#data)); the TEP dataset is not
included and keeps the terms of its Harvard Dataverse record.

## Citation

If you use this code, please cite:

```bibtex
@article{wei2026agentrca,
  title   = {Agentic Root Cause Analysis through Evidence-Grounded Reasoning without Fault Samples},
  author  = {Wei, Amaury and Fink, Olga},
  journal = {arXiv preprint arXiv:2607.22385},
  year    = {2026}
}
```
