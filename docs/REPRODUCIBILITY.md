# Reproduction protocol

## Reproduce the current journal archive

The [version cited in the manuscript](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) contains the constructed and event-camera studies. From the repository root, run `python evidence/neural-networks-2026-12-06/download_evidence.py` using Python 3.11 or later. Open the resulting ZIP and follow its `README.txt` for the study-specific commands. The sections below document the original verifier and training studies.

## 1. Inspect saved evidence (no data download, no training)

Run `python scripts/verify_artifact.py`. It checks package hashes, preserved source manifests, ZIP CRCs and key recorded numerical outcomes. It does not rerun training or certify proof correctness. The seven original verifier archives and the original SHD training archive preserve original outcomes. Do not overwrite them with reruns.

## 2. Reexecute the frozen confirmation

Install `requirements-verification.txt` and run the two commands in the root README. `run_fresh.py` refuses an existing output directory. It executes the original protocol unchanged and verifies that the workflow produced a complete valid outcome. Parent stage ceilings sum to 675 seconds; dependency installation is outside this budget. A slow machine may produce an incomplete result. Keep it. The script never tunes parameters or replaces seeds after inspecting results.

The frozen inputs use seeds 91411 and 91433; all 32 models remain included. The expected source and input hashes are embedded in the original manifests. Original Colab used Python 3.13.16, NumPy 2.1.3, SciPy 1.16.3. The packaging replay used Python 3.12.14, NumPy 2.3.5 and SciPy 1.17.0 and matched the original scientific outcomes. `requirements-verification.txt` pins this tested replay environment; `requirements-original-colab.txt` records the original confirmation versions. This replay does not create a new cohort.

## 3. Reproduce the other studies

The strengthened comparison is documented in `docs/SCROWN_COMPARISON.md` and `TempoCert_SNN_Optimized_Affine_Colab.ipynb`. It adds no new independent models.

Each row names the corresponding self-contained notebook in `notebooks/`. Open in Colab and run all cells once, preserving the downloaded ZIP even for failures.

| Study | Notebook |
|---|---|
| Block A, including branching | `TempoCert_SNN_BlockA_Colab.ipynb` |
| Matched rounding pilot | `TempoCert_SNN_CountOBBT_Colab.ipynb` |
| Internal generalization | `TempoCert_SNN_Internal_Generalization_Colab.ipynb` |
| Matched SMT decisions | `TempoCert_SNN_Symbolic_Comparison_Colab.ipynb` |
| Limited fixed-slope affine adapter | `TempoCert_SNN_SCrown_Adaptation_Colab.ipynb` |
| Fresh confirmation | `TempoCert_SNN_Fresh_Confirmation_Colab.ipynb` |
| SHD count-cut cost | `TempoCert_SNN_SHD_CountCutCost_Colab.ipynb` |
| SHD three-arm training | `TempoCert_SNN_SHD_Training_Colab.ipynb` |

The verification notebooks use CPU. The symbolic notebook pins Z3 4.15.4. The SHD cost notebook includes the fixed panel and exported model and does not download the dataset. Read the original configuration and `docs/PROTOCOL_EN.txt` inside each experiment root for its limits; do not transfer one suite's budget to another.

The SHD training notebook is a historical protocol preserved for replay. Statements such as 'has not been run locally' describe its original preparation date; original uploaded training results are now included. Its use of 'independent audit' means a separate audit implementation, not an external research group. It pins NumPy 2.1.3, h5py 3.15.1, SciPy 1.17.0 and records installed PyTorch. Use its own environment rather than the verification requirements. The initial common model export (`inputs/prior6b/models/snn.json`) and frozen split/configuration inputs are in `experiments/shd_training/TempoCert_SNN/`. The three final checkpoints are in `evidence/Historical_Training_Results.zip`.

Only the official SHD training data are fetched. The preparation code records the URL and verifies compressed and HDF5 SHA-256 values in `configs/phase6b.json`; the raw data are not bundled. The split has 7,356 training and 800 validation examples, with a 20-example certification panel. These are exposed development data, not official-test or speaker-held-out evaluation. The notebook enforces stage limits and retains partial results. Do not start this expensive training notebook merely to verify artifact integrity.

## 4. Regenerate manuscript figures

```bash
python -m pip install -r requirements-figures.txt
python paper_assets/generate_figures.py
```

This reads the archived source summaries and creates the five PDF/SVG/PNG figures. It does not run experiments. `paper_assets/Figure_Data.json` identifies the data hashes. The paper's supporting records and bibliography are included; author-identifying submission forms and unrelated papers are excluded.

## 5. Record a replication

Record OS, CPU/GPU, Python and package versions, immutable source commit, exact commands, original frozen hashes, logs, completion/fallback counts and all outcomes. Compare counts exactly and gaps with an explicit numerical tolerance; do not demand matching wall times. Keep original frozen evidence and new results separate. A replay on the same inputs does not increase sample size.
