# Manuscript evidence

> “Neural Networks” in the archived folder name and commit message refers to an earlier submission. The same archived code, data and results support the manuscript submitted to *Information and Computation*.

The [archived research data and code](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) accompany *TempoCert-SNN: Integer Prefix-Count Bounds for Count-Preserving Spike-Retiming Verification*. The manuscript links to this directory at commit `6d71b149af1b`.

## Study records

| Study | Public record |
| --- | --- |
| Constructed models and exploratory SHD training | [Numerical summaries for the five figures](../paper_assets/Figure_Data.json) |
| Fresh 32-model confirmation | [Frozen cases](../experiments/fresh/TempoCert_SNN_Fresh_Confirmation/Verifier/frozen_inputs/frozen_cases.json) and [replay instructions](../docs/REPRODUCIBILITY.md) |
| Two-stage DVS Gesture classifier | [Development-set results and solver outcomes](gesture_summary.json) |

The [archive contents](https://github.com/bahgatayasi-lab/TempoCert-SNN/blob/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06/archive-contents.txt) list the code, derived inputs, fitted models, per-recording outputs and replay instructions for the full set of experiments.

## Download the cited version

Save the [download script](https://github.com/bahgatayasi-lab/TempoCert-SNN/blob/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06/download_evidence.py) and [archive manifest](https://github.com/bahgatayasi-lab/TempoCert-SNN/blob/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06/archive-manifest.json) in the same directory using GitHub’s **Download raw file** button. From that directory, run the following command with Python 3.11 or later.

```sh
python download_evidence.py --ref 6d71b149af1b163a02cb5ea8f8f266c6f6549622
```

The script checks each of the 62 parts and assembles `TempoCert_Research_Data_and_Code.zip`. The complete file is 259,452,875 bytes and has SHA-256 digest `64b392a6c3ea28180014e892f43d7d0193196eb15c54563b5d0025ea4998ce65`.
