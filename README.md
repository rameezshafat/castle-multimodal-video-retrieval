# Multimodal Video Retrieval over the CASTLE 2024 Dataset

This repository contains the code, notebooks, report source, and saved retrieval results for a multimodal video retrieval system built on the CASTLE 2024 dataset.

The project compares three retrieval approaches:
- CLIP-based visual retrieval
- BM25-based transcript retrieval
- Hybrid retrieval that combines both signals

## What is kept in this repository

This repo is set up to keep the parts that are most useful for GitHub review and reproducibility:
- `Notebooks/` - development and experiment notebooks
- `interactive.py` - interactive retrieval interface
- `make_figures.py` - figure generation script
- `setup_env.sh` - environment setup helper
- `results/` - saved TSV retrieval outputs
- `report.tex` and `references.bib` - report source
- report figures used in the write-up (`fig_*.png`, `fig_*.pdf`)

## What is intentionally ignored

Large generated artifacts and local build clutter are excluded from version control, including:
- FAISS indexes
- NumPy embedding arrays
- BM25 pickle files
- generated `MOS_Output*` directories
- zipped output archives
- LaTeX build files
- temporary page-check PNGs created while debugging layout
- OS/editor cache files

## Main files

- `interactive.py` - command-line search interface
- `Notebooks/castle_retrieval.ipynb` - retrieval workflow notebook
- `Notebooks/castle_index_builder_v2_vscode_fixed.ipynb` - indexing notebook
- `Notebooks/castle_run.py` - supporting script
- `results/` - query outputs for CLIP, BM25, and hybrid retrieval
- `report.tex` - final report source

## Running the project

The exact dataset files are not included in this repository, so full indexing cannot be reproduced from GitHub alone unless the CASTLE data is available locally.

Typical workflow:
1. Set up the environment with `setup_env.sh`
2. Use the notebooks to build indexes and run experiments
3. Use `interactive.py` for interactive retrieval
4. Inspect outputs in `results/`

## Notes for GitHub upload

Before uploading, it is a good idea to keep only the source files, notebooks, report source, figures, and final results. Generated indexes and intermediate outputs can be recreated locally and are usually too large or noisy for a clean repository.
