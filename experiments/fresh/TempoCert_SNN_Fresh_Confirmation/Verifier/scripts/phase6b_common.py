"""Shared Phase 6B data and provenance utilities (no official-test reader)."""
import hashlib, json
from pathlib import Path
import numpy as np
from tempocert_snn.events import EventStream
ROOT = Path(__file__).resolve().parents[1]
def read(path): return json.loads(Path(path).read_text())
def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n'); tmp.replace(path)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while chunk := f.read(1 << 20): h.update(chunk)
    return h.hexdigest()
def ranked(indices, seed, label):
    return sorted(map(int, indices), key=lambda i: hashlib.sha256(f'{seed}:official_train:{label}:{i}'.encode()).hexdigest())
def split_indices(labels, c):
    labels = np.asarray(labels)
    if labels.ndim != 1 or set(labels.tolist()) != set(range(c['classes'])):
        raise ValueError('The official training source must contain all configured classes.')
    train, validation, panel = [], [], []
    for y in range(c['classes']):
        ids = ranked(np.flatnonzero(labels == y), c['split_seed'], y)
        n = c['validation_per_class']
        if len(ids) <= n: raise ValueError('Insufficient training examples in a class.')
        validation += ids[:n]; train += ids[n:]
        panel += ranked(ids[:n], c['panel_seed'], y)[:c['panel_per_class']]
    assert not set(train) & set(validation)
    return dict(train=sorted(train), validation=sorted(validation), panel=panel)
def preprocess(times, units, c):
    t = np.asarray(times, dtype=np.float64); raw_u = np.asarray(units)
    if t.ndim != 1 or t.shape != raw_u.shape or not np.isfinite(t).all() or not np.isfinite(raw_u).all():
        raise ValueError('Malformed spike arrays.')
    if not np.all(raw_u == np.floor(raw_u)) or np.any((raw_u < 0) | (raw_u >= c['units'])):
        raise ValueError('Invalid input-channel IDs.')
    u = raw_u.astype(np.int64)
    valid = (t >= 0) & (t < c['window_seconds'])
    bins = np.floor(t[valid] * c['horizon'] / c['window_seconds']).astype(int)
    # Guard the rare floating-point upper-bound rounding case explicitly.
    bins = np.minimum(bins, c['horizon'] - 1)
    bands = u[valid] * c['lines'] // c['units']
    pairs = sorted(set(zip(bands.tolist(), bins.tolist())))
    stream = EventStream.from_pairs(c['horizon'], c['lines'], pairs)
    return stream, dict(raw_spikes=len(t), outside_window=int((~valid).sum()),
                       within_window=int(valid.sum()), processed_events=len(pairs),
                       merged_same_band_bin=int(valid.sum())-len(pairs),
                       occupied_lines=len(set(bands.tolist())))
def stream_of(row, c): return EventStream.from_pairs(c['horizon'], c['lines'], row['events'])
def check_manifest():
    for name, expected in read(ROOT / 'SOURCE_SHA256.json').items():
        p = (ROOT / name).resolve()
        if not p.is_relative_to(ROOT.resolve()) or sha(p) != expected:
            raise ValueError('Source integrity mismatch: ' + name)
