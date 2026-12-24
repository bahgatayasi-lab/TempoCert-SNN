# TempoCert-SNN

TempoCert-SNN verifies whether a spiking classifier keeps its prediction when input spikes move in time. Each spike stays on its original input line and moves at most a fixed number of time bins. The verifier combines shared event assignments with integer bounds on cumulative spike counts.

[Results](docs/RESULTS.md) · [Threat model](docs/THREAT_MODEL.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Computational evidence](evidence/README.md)

## Manuscript evidence

The [research data and code archive](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) is the snapshot cited in the submitted manuscript (commit `6d71b149af1b`, 6 December 2026). “Neural Networks” in the archived folder name and commit message refers to an earlier submission. The same archived code, data and results support the manuscript submitted to *Information and Computation*. The [evidence guide](evidence/README.md) lists the study records and explains how to download that exact version.

## Reproduce the 32-model confirmation

In a fresh Python 3.12 environment, run these commands from the repository root.

```bash
python scripts/verify_artifact.py
python -m pip install -r requirements-verification.txt
python scripts/run_fresh.py --output runs/fresh
python scripts/compare_fresh.py --run runs/fresh
```

The integer bounds certified 13 of the 32 constructed models. The same relaxation with continuous bounds certified 10. Exact enumeration found 27 robust models across 4,353 legal schedules. You can also [run this experiment in Google Colab](https://colab.research.google.com/github/bahgatayasi-lab/TempoCert-SNN/blob/main/notebooks/TempoCert_SNN_Fresh_Confirmation_Colab.ipynb).

## Event-camera results

The full-width N-MNIST study improved the bounds on all 50 evaluated recordings and certified zero decisions. In a separate two-stage DVS Gesture study, the fast bound and an exact solver together certified 15 correct decisions on 230 development clips. Feasible retimings gave an upper bound of 134 robust correct decisions. A matched count-only classifier guaranteed 156 on the same clips. The [results and scope](docs/RESULTS.md) explain the two experiments.

## Citation

Bahgat Ayasi, Ángel M. García-Vico, Mohammed Maree and Ahmed Ewais. *TempoCert-SNN: Integer Prefix-Count Bounds for Count-Preserving Spike-Retiming Verification*.

[Citation and original evidence snapshot](CITATION.md) · [Rights and attribution](LICENSE_NOTICE.md)
