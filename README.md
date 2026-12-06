# TempoCert-SNN

Reproducibility companion for **TempoCert-SNN: Integer Prefix-Count Bounds for Count-Preserving Spike-Retiming Verification**.

This is a research artifact prepared for journal submission. It is not an accepted publication or an independently validated solver. The public repository is https://github.com/bahgatayasi-lab/TempoCert-SNN. Cite an immutable commit for reproducibility; no archival DOI is assigned.

The contribution is a restricted verification method: shared retiming assignments, sound prefix-count bounds and integer rounding for delayed subtractive-reset LIF networks. It does not establish successful certified training on SHD or a complete reproduction of published S-CROWN.

## Neural Networks submission evidence

The [research data and code for the revised study](evidence/neural-networks-2026-12-06/README.md) include the N-MNIST and DVS Gesture experiments, the complete journal archive, replay instructions and checksums. The [DVS Gesture solver audit](evidence/neural-networks-2026-12-06/preview/solver_audit.json) records the 15 proven decisions and upper bound of 134 on the 230-clip development set. The matched count classifier guarantees 156.

The companion manuscript is by Bahgat Ayasi, Ángel M. García-Vico, Mohammad Maree, and Ahmad Ewes. The [evidence snapshot cited in the manuscript](https://github.com/bahgatayasi-lab/TempoCert-SNN/tree/6d71b149af1b163a02cb5ea8f8f266c6f6549622/evidence/neural-networks-2026-12-06) contains `TempoCert_Research_Data_and_Code.zip` in 62 checksummed parts. With Python 3.11 or later, run the following command from a clone of the repository to recreate the journal ZIP.

```shell
python evidence/neural-networks-2026-12-06/download_evidence.py
```

## Quick start

Use Python 3.12 in a fresh virtual environment. The packaging replay uses the environment recorded in `provenance/packaging_validation.json`; the original Colab environments remain in the original results.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
python -m pip install -r requirements-verification.txt
python scripts/verify_artifact.py
python scripts/run_fresh.py --output runs/fresh
python scripts/compare_fresh.py --run runs/fresh
```

Windows users can activate `.venv\Scripts\activate` instead. `verify_artifact.py` only checks saved integrity and recorded evidence. `run_fresh.py` executes the frozen 32-case study and all its stages. `compare_fresh.py` compares scientific outcomes, excluding hardware-dependent times. A mismatch must be investigated and retained; it must not trigger seed replacement or automatic tuning.

For Colab, open a notebook from `notebooks/` in Google Colab and select **Runtime > Run all**. The notebooks embed their source, so no project ZIP upload is needed. Start with `TempoCert_SNN_Fresh_Confirmation_Colab.ipynb` (CPU). Training is a separate, longer notebook; use a GPU if available. Notebook outputs were cleared for release; original recorded outcomes are in `evidence/`.

## Repository map

| Directory | Purpose |
|---|---|
| `experiments/` | Nine source trees, including SHD training and its initial inputs |
| `notebooks/` | Nine self-contained Colab notebooks; English instructions |
| `evidence/original_runs/` | Seven original uploaded verifier result ZIPs |
| `evidence/Historical_Training_Results.zip` | Original three-arm SHD run, including three final checkpoints |
| `evidence/Supporting_Evidence.zip` | Paper evidence, exact audits, protocols and summaries |
| `paper_assets/` | Five figures, source data, figure generator and bibliography |
| `provenance/` | Source hashes, attachment inventory, audit and replay record |
| `docs/` | Reproduction protocol, scope, limitations and release instructions |

See [reproduction instructions](docs/REPRODUCIBILITY.md), [results](docs/RESULTS.md), [threat model](docs/THREAT_MODEL.md), and [scope and limitations](docs/LIMITATIONS.md).

## Main result and boundaries

On 32 frozen confirmation models, the recorded R0/R1/R2 certificate counts are **10/10/13**, against 27 exactly robust models. R2 reduces the mean exact gap by about **29.41%** relative to R1. The two limited fixed-slope affine adaptations certify 5 and 6 cases. A subsequent one-sweep slope search strengthens the transport adapter to 10 certificates on the same models, versus 13 for R2; see [the strengthened comparison](docs/SCROWN_COMPARISON.md). All are nominal-winner invariance results on constructed models, not dataset accuracy.

The SHD three-arm continuation reports **zero radius-one SNN certificates out of 20 panel examples in every arm**. Negative, incomplete and fallback outcomes are retained. These results cannot support a claim of successful certified training or state-of-the-art dataset robustness.

## Citation and rights

See [CITATION.md](CITATION.md) and [LICENSE_NOTICE.md](LICENSE_NOTICE.md). Author metadata has been supplied; a reuse license still requires owner confirmation. Public visibility by itself is not an open-source license. Dependencies and external datasets retain their own licenses. No third-party verifier implementation is claimed as original or bundled as a full published baseline.
