# TempoCert-SNN — Phase 6B corrective training

Open TempoCert_SNN_Phase6B_Training_Colab.ipynb in Google Colab, select a T4 GPU if available, upload the matching TempoCert_SNN_Phase6B_Training.zip when prompted, and run all cells. Return the downloaded colab_6b_training_<id>.zip results archive. The notebook and all its notes/output are English.

This is one bounded comparison within Phase 6B: clean continuation, timing-adversarial training, and certificate-aware training. Each starts from the same saved SNN and receives five additional epochs. A clean continuation controls for the benefit of extra training. The original frozen clean and linear baselines are retained. No model is selected on the final test.

The project includes the previously audited checkpoint and development records. It downloads only the checksum-pinned official SHD training source; an existing matching Colab cache can be reused. This corrective SHD run has not been executed locally. Included reference checks use synthetic data only, apart from a disclosed solver-runtime probe without parameter updates.

Read docs/CORRECTIVE_TRAINING_PROTOCOL_EN.md for losses, budgets, numerical scope and fixed planning thresholds. The LP training loss is a floating-point optimization surrogate. Only the unchanged sound evaluation pipeline issues certificates. Exact-real model guarantees remain distinct from GPU rounding and from raw-spike perturbations before preprocessing.

All failures, partial runs, negative results and both robust-training arms must be kept. The notebook exports available results even after a subprocess failure. Do not change seeds, coefficients, epochs or thresholds after inspecting the outcome.
