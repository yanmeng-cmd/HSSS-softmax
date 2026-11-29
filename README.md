# HSSS Softmax

This repository contains the RTL implementation and model-level evaluation scripts for HSSS approximate Softmax, including GPU-accelerated Longformer evaluation and SFT recovery.

## Directory Layout

```text
rtl/        Verilog RTL for HSSS Softmax (Vivado 2022.2).
testbench/  Basic RTL testbench.
model/      Python model-level evaluation scripts.
tests/      Runner and numerical consistency tests.
```

The `model/` directory contains:

```text
python/                 BERT GLUE/SQuAD evaluation.
longformer_imdb/        Longformer IMDb classification.
longformer_wiki/        Longformer WikiText-2 MLM evaluation.
longformer_common/      Shared HSSS, GPU and SFT implementation.
softmax_edge_model.py   Python reference model aligned with RTL.
RESULTS_SUMMARY.md      Recorded full-test Longformer results (block8).
```

## Usage

Create the Python environment:

```bash
cd model
make bert env
```

Run BERT evaluations:

```bash
make bert glue
make bert squad
```

Run the BERT block-4 comparison:

```bash
make bert glue PROFILE=HSSS-Softmax-block4
make bert squad PROFILE=HSSS-Softmax-block4
```

Create the Longformer environments and download the required assets:

```bash
make longformer imdb env
make longformer wiki env
```

Run Longformer IMDb classification at 1K and 2K context limits:

```bash
make longformer imdb 1k
make longformer imdb 2k
```

Run Longformer WikiText-2 MLM at 1K, 2K and 4K context limits:

```bash
make longformer wiki 1k
make longformer wiki 2k
make longformer wiki 4k
```

Longformer commands evaluate the full test split using CUDA when available and report three results: `Baseline` (original model), `HSSS` (direct Softmax replacement), and `HSSS (SFT)` (fine-tuning after replacement).

The first run fine-tunes the HSSS model and caches its weights in `model/.cache/sft/`; later runs with the same configuration reuse them across context lengths.

Load existing HSSS fine-tuned weights without training:

```bash
make longformer imdb 1k SFT_MODEL=/path/to/imdb_checkpoint
make longformer wiki 4k SFT_MODEL=/path/to/wiki_checkpoint
```

The default profile is `HSSS-Softmax-block8`. Results are listed in [RESULTS_SUMMARY.md](model/RESULTS_SUMMARY.md).

The Makefile manages `model/.venv` automatically; manual activation is not required. Weights, datasets and caches are excluded from Git.

Run consistency tests from the repository root:

```bash
python -m unittest discover -s tests -v
```
