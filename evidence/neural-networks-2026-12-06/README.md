# TempoCert-SNN research data and code

This directory publishes the computational supplement for *TempoCert-SNN: Integer Prefix-Count Bounds for Count-Preserving Spike-Retiming Verification*. The complete ZIP is 259,452,875 bytes. It includes 3,307 checksummed files plus the checksum manifest. The ZIP was split into 62 parts for storage on GitHub.

## Download the full archive

With a local copy of the repository, run this command from its root using Python 3.11 or later. The script uses the Python standard library and verifies the size and SHA-256 of each part and the complete archive.

```shell
python evidence/neural-networks-2026-12-06/download_evidence.py
```

Alternatively, download [download_evidence.py](download_evidence.py) and [archive-manifest.json](archive-manifest.json) into the same directory and run `python download_evidence.py`. The script downloads any missing parts directly from GitHub. To use a particular repository revision, pass `--ref COMMIT_SHA`. The file produced is `TempoCert_Research_Data_and_Code.zip`. Its SHA-256 is `64b392a6c3ea28180014e892f43d7d0193196eb15c54563b5d0025ea4998ce65`.

## Read the results

The [archive contents](archive-contents.txt) describe the experiment folders and replay commands. The [two-stage gesture protocol](preview/protocol.json), [full development summary](preview/dev_summary.json), [solver audit](preview/solver_audit.json), [count voting audit](preview/vote_audit.json) and [numerical checks](preview/audit.json) are also available individually. These are byte-identical copies of the corresponding files in the ZIP.

On the 230-clip DVS Gesture development set, the fast bound proved 13 primary-checkpoint predictions robust. CP-SAT proved four on the 33-clip subset, including two already covered. The union is 15. Feasible timing changes give an upper bound of 134, and the matched count classifier guarantees 156 correct decisions. The model-specific two-stage certificate is distinct from the original prefix-count linear relaxation. The official gesture test set was reserved.

The archive includes the constructed studies and exploratory SHD records, N-MNIST experiments, performer-disjoint DVS Gesture studies, model exports, derived inputs, numerical results, and verification and replay code. Dataset and software notices in the source materials continue to apply.
