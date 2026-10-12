"""Checksum-pinned, all-class SHD official-training preparation only."""
import argparse, gzip, hashlib, shutil, urllib.request
from pathlib import Path
import numpy as np
from phase6b_common import ROOT, read, dump, sha, split_indices, preprocess

def prepare(config, raw_dir, output):
    import h5py
    c = read(config); raw = Path(raw_dir); raw.mkdir(parents=True, exist_ok=True)
    source = c['source']; compressed = raw / 'shd_train.h5.gz'; h5 = raw / 'shd_train.h5'
    # Deliberately no test URL, fallback mirror, or test-loading option.
    if not compressed.exists():
        partial = raw / 'shd_train.h5.gz.partial'
        print('Downloading the official SHD training archive only (~125 MiB).', flush=True)
        with urllib.request.urlopen(source['url'], timeout=120) as response, partial.open('wb') as f:
            shutil.copyfileobj(response, f)
        if sha(partial) != source['compressed_sha256']: raise ValueError('Compressed source SHA256 mismatch.')
        partial.replace(compressed)
    if sha(compressed) != source['compressed_sha256']: raise ValueError('Compressed source SHA256 mismatch.')
    if not h5.exists():
        partial = raw / 'shd_train.h5.partial'
        with gzip.open(compressed, 'rb') as f, partial.open('wb') as g: shutil.copyfileobj(f, g)
        if sha(partial) != source['h5_sha256']: raise ValueError('Uncompressed source SHA256 mismatch.')
        partial.replace(h5)
    if sha(h5) != source['h5_sha256']: raise ValueError('Uncompressed source SHA256 mismatch.')
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    with h5py.File(h5, 'r') as f:
        labels = np.asarray(f['labels'], dtype=int)
        if len(labels) != source['examples']: raise ValueError('Unexpected source size.')
        splits = split_indices(labels, c)
        names = [v.decode() if isinstance(v, bytes) else str(v) for v in f['extra/keys'][:]]
        speakers = np.asarray(f['extra/speaker'], dtype=int)
        dump(out/'split_frozen.json', dict(config_sha256=sha(config), source=source, indices=splits,
            labels=labels.tolist(), speakers=speakers.tolist(), class_names=names,
            policy='SHA256 stratified development split; not speaker-disjoint; earlier development exposure is possible.'))
        dense = np.zeros((len(labels), c['horizon'], c['lines']), dtype=np.uint8)
        for i, y in enumerate(labels):
            try:
                s, stats = preprocess(f['spikes/times'][i], f['spikes/units'][i], c)
                dense[i] = s.to_dense()
                rows.append(dict(source='official_train', index=i, label=int(y), speaker=int(speakers[i]),
                                 preprocessing=stats))
            except Exception as exc: errors.append(dict(index=i, label=int(y), error=repr(exc)))
            if (i+1) % 1000 == 0: print('Preprocessed:', i+1, '/', len(labels), flush=True)
    dump(out/'preprocessing_failures.json', errors)
    if errors: raise ValueError('Preprocessing failed; no examples will be silently dropped.')
    np.savez_compressed(out/'development.npz', x=dense, labels=labels)
    # Full rows are kept once. Variable event counts, including zero, are retained.
    dump(out/'development_rows.json', rows)
    counts = np.array([r['preprocessing']['processed_events'] for r in rows])
    report = dict(source=source, splits={k:len(v) for k,v in splits.items()},
        events_min=int(counts.min()), events_median=float(np.median(counts)), events_max=int(counts.max()),
        empty_examples=int((counts==0).sum()), failures=0,
        totals={k:sum(r['preprocessing'][k] for r in rows) for k in rows[0]['preprocessing']},
        train_speakers=sorted(set(speakers[splits['train']].tolist())),
        validation_speakers=sorted(set(speakers[splits['validation']].tolist())),
        official_test_opened=False, split_sha256=sha(out/'split_frozen.json'),
        dataset_sha256=sha(out/'development.npz'), rows_sha256=sha(out/'development_rows.json'))
    dump(out/'preprocessing_report.json', report); print('Preparation complete:', report['splits'], flush=True)
if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(ROOT/'configs/phase6b.json'))
    p.add_argument('--raw-dir',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    prepare(a.config,a.raw_dir,a.output)
