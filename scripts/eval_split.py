"""Evaluate on naive_safe validation or, ONCE FROZEN, final test.
python -m scripts.eval_split --experiment EXP_ID --split naive_safe --threshold 0.5
python -m scripts.eval_split --experiment EXP_ID --split test --threshold 0.45 --final-test
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.data.carvana import load_manifest, load_pair
from src.evaluation.metrics import binary_segmentation_metrics
from src.models.classical.superpixel_rf import SuperpixelRF

ROOT = Path(__file__).resolve().parents[1]


def main(experiment_id, split, threshold, final_test):
    if split == 'test' and not final_test:
        raise ValueError('Final test requires --final-test; run only after pipeline is frozen')
    if split == 'naive_safe':
        manifest = ROOT / 'data/splits/naive_safe/val.csv'
    elif split == 'test':
        manifest = ROOT / 'data/splits/test.csv'
    else:
        raise ValueError('Unsupported split')
    exp = ROOT / 'outputs/experiments' / experiment_id
    suffix = f'{split}_{threshold:.2f}'.replace('.', 'p')
    out_metrics = exp / f'metrics_{suffix}.csv'
    out_summary = exp / f'summary_{suffix}.json'
    if out_summary.exists():
        raise FileExistsError(f'Already evaluated: {out_summary}; refusing to overwrite')
    model = SuperpixelRF(exp / 'model.joblib', exp / 'config.json')
    image_size = tuple(model.config['image_size'])
    df = load_manifest(manifest, ROOT)
    rows = []
    for i, (_, record) in enumerate(df.iterrows(), 1):
        image, truth = load_pair(record['image'], record['mask'], size=image_size)
        start = perf_counter()
        prediction, _ = model.predict(image, threshold=threshold)
        latency_ms = (perf_counter() - start)*1000
        metrics = binary_segmentation_metrics(prediction, truth)
        rows.append(dict(image=Path(record['image']).name, vehicle_id=record['vehicle_id'],
                         view=record['view'], **metrics, latency_ms=latency_ms))
        if i % 25 == 0:
            print(f'{i}/{len(df)}')
    result = pd.DataFrame(rows)
    columns = ['dice', 'iou', 'precision', 'recall', 'latency_ms']
    result.to_csv(out_metrics, index=False)
    summary = dict(experiment_id=experiment_id, evaluation_split=split,
                   images=len(result), decision_threshold=threshold,
                   metrics={col:float(result[col].mean()) for col in columns})
    out_summary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Saved {out_metrics} and {out_summary}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    p.add_argument('--split', required=True, choices=['naive_safe', 'test'])
    p.add_argument('--threshold', type=float, required=True)
    p.add_argument('--final-test', action='store_true')
    args = p.parse_args()
    main(args.experiment, args.split, args.threshold, args.final_test)
