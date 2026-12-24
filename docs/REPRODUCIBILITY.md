# Reproducing the experiments

## Replay the fresh confirmation

The [confirmation protocol](../experiments/fresh/TempoCert_SNN_Fresh_Confirmation/confirmation_protocol.json) fixes the 32 models, the solver budgets and the comparison criteria. The code checks the frozen inputs and enumerates every legal schedule on these constructed cases.

From the repository root, use a fresh Python 3.12 environment and an unused output path.

```bash
python scripts/verify_artifact.py
python -m pip install -r requirements-verification.txt
python scripts/run_fresh.py --output runs/fresh
python scripts/compare_fresh.py --run runs/fresh
```

The comparison checks certificate counts, exact coverage, numerical gaps and fallback counts. Wall times depend on the machine. The [Colab notebook](../notebooks/TempoCert_SNN_Fresh_Confirmation_Colab.ipynb) runs the same commands and prints the revision it used.

## Regenerate the figures

```bash
python -m pip install -r requirements-figures.txt
python paper_assets/generate_figures.py
```

The script generates five figures in PDF, SVG and PNG from [the saved numerical summaries](../paper_assets/Figure_Data.json). It writes to `paper_assets/` in your working copy.

## Reproduce the event-camera and training studies

The [archive cited in the manuscript](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) contains the original code, models, derived inputs and Colab notebooks for these studies. Follow the [version-specific download instructions](../evidence/README.md#download-the-cited-version) to retrieve the archived files and verify their checksum. The [study records](../evidence/README.md#study-records) link to results you can inspect individually.
