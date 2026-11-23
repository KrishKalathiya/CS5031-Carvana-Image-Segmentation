"""Protected-test-safe image-level split + SLIC/RF training.
Run: python -m scripts.train_naive_rf
Leaves the original data/splits/test.csv completely excluded.
"""
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.data.carvana import load_manifest, load_pair
from src.models.classical.slic import slic_regions
from src.models.classical.features import extract_region_features, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / 'data' / 'splits'
SEED = 42
BUDGET = 500_000
SAMPLED_REGIONS_PER_IMAGE = 200


def make_naive_manifests():
    # Re-split ONLY the 4,320 development images. The 768 test images stay isolated.
    train = load_manifest(SPLITS / 'train.csv', ROOT)
    val = load_manifest(SPLITS / 'val.csv', ROOT)
    test = load_manifest(SPLITS / 'test.csv', ROOT)
    dev = pd.concat([train, val], ignore_index=True)
    if dev['image'].duplicated().any():
        raise ValueError('Duplicate development image paths')
    test_images = set(test['image'].astype(str))
    if set(dev['image'].astype(str)) & test_images:
        raise ValueError('TEST LEAKAGE: development/test images overlap')
    if set(dev['vehicle_id'].astype(str)) & set(test['vehicle_id'].astype(str)):
        raise ValueError('TEST LEAKAGE: development/test vehicle IDs overlap')
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(dev))
    train_len = len(train)  # 3,552 images, same as vehicle-level experiment
    naive_train = dev.iloc[order[:train_len]].reset_index(drop=True)
    naive_val = dev.iloc[order[train_len:]].reset_index(drop=True)
    out = SPLITS / 'naive_safe'
    out.mkdir(parents=True, exist_ok=True)
    naive_train.to_csv(out / 'train.csv', index=False)
    naive_val.to_csv(out / 'val.csv', index=False)
    print(f'Naive-safe image-level split: {len(naive_train)} train / {len(naive_val)} val; test untouched')
    return naive_train, out


def main():
    manifest, split_dir = make_naive_manifests()
    rng = np.random.default_rng(SEED)
    feature_parts, label_parts = [], []
    print(f'Extracting up to {SAMPLED_REGIONS_PER_IMAGE} randomly selected regions per training image')
    for i, (_, record) in enumerate(manifest.iterrows(), 1):
        image, mask = load_pair(record['image'], record['mask'], size=(768, 512))
        regions = np.asarray(slic_regions(image, n_segments=800, compactness=10, sigma=1))
        feats = extract_region_features(image, regions)
        ids = feats.index.to_numpy(dtype=np.int64)
        if not np.isin(ids, np.unique(regions)).all():
            raise ValueError('Feature region IDs do not match SLIC region map')
        count = np.bincount(regions.ravel().astype(np.int64))
        car_count = np.bincount(regions.ravel().astype(np.int64),
                                weights=np.asarray(mask).ravel().astype(np.float64), minlength=len(count))
        labels = (car_count[ids] / count[ids] >= 0.5).astype(np.uint8)
        picks = rng.choice(len(ids), size=min(SAMPLED_REGIONS_PER_IMAGE, len(ids)), replace=False)
        feature_parts.append(feats.iloc[picks][FEATURE_COLUMNS].to_numpy(dtype=np.float32))
        label_parts.append(labels[picks])
        if i % 100 == 0:
            print(f'Processed {i}/{len(manifest)} images')
    X = np.concatenate(feature_parts)
    y = np.concatenate(label_parts)
    if len(X) > BUDGET:
        picks = rng.choice(len(X), size=BUDGET, replace=False)
        X, y = X[picks], y[picks]
    if not np.isfinite(X).all() or len(np.unique(y)) != 2:
        raise ValueError('Invalid features or labels')
    print(f'Training from {len(X):,} regions ({np.mean(y):.1%} foreground)')
    model = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_leaf=5,
                                   max_features='sqrt', random_state=SEED, n_jobs=-1)
    started = perf_counter()
    model.fit(X, y)
    elapsed = perf_counter() - started
    experiment_id = f'rf_naive_safe_{len(X)//1000}k_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:6]}'
    experiment_dir = ROOT / 'outputs' / 'experiments' / experiment_id
    experiment_dir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, experiment_dir / 'model.joblib')
    config = dict(seed=SEED, split='naive_safe', training_images=len(manifest),
                  training_vehicles=int(manifest['vehicle_id'].nunique()),
                  training_regions=len(X), image_size=[768, 512], n_segments=800,
                  compactness=10, sigma=1, feature_columns=FEATURE_COLUMNS,
                  n_estimators=200, max_depth=20, min_samples_leaf=5,
                  max_features='sqrt', training_seconds=elapsed,
                  experiment_id=experiment_id, max_training_regions=BUDGET,
                  sampling_strategy='up to 200 random regions/image; global 500k cap',
                  validation_manifest=str((split_dir / 'val.csv').relative_to(ROOT)))
    (experiment_dir / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'Experiment: {experiment_id}')
    print(f'RF trained in {elapsed:.1f}s; run eval_split for naive_safe validation')


if __name__ == '__main__':
    main()
