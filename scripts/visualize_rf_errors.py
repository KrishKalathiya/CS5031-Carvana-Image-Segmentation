"""Make a compact error-analysis figure for the frozen vehicle-level RF.
Run: python -m scripts.visualize_rf_errors --experiment EXPERIMENT_ID
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.carvana import load_manifest, load_pair
from src.evaluation.metrics import binary_segmentation_metrics
from src.models.classical.superpixel_rf import SuperpixelRF

ROOT = Path(__file__).resolve().parents[1]


def main(experiment_id, threshold=0.45):
    exp_dir = ROOT / 'outputs' / 'experiments' / experiment_id
    model = SuperpixelRF(exp_dir / 'model.joblib', exp_dir / 'config.json')
    image_size = tuple(model.config['image_size'])

    sweep_path = exp_dir / 'threshold_sweep_per_image.csv'
    if not sweep_path.exists():
        raise FileNotFoundError('Run tune_classical_threshold.py first')
    metrics = pd.read_csv(sweep_path)
    metrics = metrics[np.isclose(metrics['threshold'], threshold)].copy()
    if metrics.empty:
        raise ValueError(f'No per-image results at threshold {threshold}')

    # Select four worst examples, ideally showing multiple views of the worst vehicle,
    # plus two median and two best examples for context.
    ranked = metrics.sort_values('dice').reset_index(drop=True)
    positions = [0, 1, 2, 3, len(ranked)//2, len(ranked)//2 + 1, len(ranked)-2, len(ranked)-1]
    chosen = ranked.iloc[positions].drop_duplicates(subset=['image'])

    manifest = load_manifest(ROOT / 'data' / 'splits' / 'val.csv', ROOT)
    manifest = manifest.copy()
    manifest['image_name'] = manifest['image'].map(lambda p: Path(p).name)
    by_name = manifest.set_index('image_name')

    n = len(chosen)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.0*n), squeeze=False)
    for row, (_, record) in enumerate(chosen.iterrows()):
        name = record['image']
        entry = by_name.loc[name]
        if isinstance(entry, pd.DataFrame):
            entry = entry.iloc[0]
        image, truth = load_pair(entry['image'], entry['mask'], size=image_size)
        pred, scores = model.predict(image, threshold=threshold)
        truth = np.asarray(truth).astype(bool)
        pred = np.asarray(pred).astype(bool)

        # Red = false positive (background predicted as car)
        # Blue = false negative (car predicted as background)
        overlay = np.array(image, copy=True)
        if overlay.dtype != np.uint8:
            overlay = np.clip(overlay * (255 if overlay.max() <= 1 else 1), 0, 255).astype(np.uint8)
        overlay = overlay.astype(np.float32)
        fp = pred & ~truth
        fn = ~pred & truth
        overlay[fp] = 0.35*overlay[fp] + 0.65*np.array([255, 45, 45])
        overlay[fn] = 0.35*overlay[fn] + 0.65*np.array([30, 100, 255])
        overlay = overlay.astype(np.uint8)

        for col, (data, title, cmap) in enumerate([
            (image, 'Original', None),
            (truth, 'Ground truth', 'gray'),
            (pred, f'RF at {threshold:.2f}', 'gray'),
            (overlay, 'Errors: red=FP, blue=FN', None),
        ]):
            ax = axes[row, col]
            ax.imshow(data, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            ax.axis('off')
            ax.set_title(f'{title}\n{name} | Dice={record["dice"]:.3f}' if col == 0 else title, fontsize=9)

    fig.tight_layout()
    out_path = exp_dir / 'error_analysis.png'
    fig.savefig(out_path, dpi=140, bbox_inches='tight')
    plt.close(fig)
    chosen[['image','vehicle_id','view','dice','iou']].to_csv(exp_dir / 'error_analysis_selection.csv', index=False)
    print(f'Saved: {out_path}')
    print(chosen[['image','vehicle_id','view','dice','iou']].to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', required=True)
    p.add_argument('--threshold', type=float, default=0.45)
    args = p.parse_args()
    main(args.experiment, args.threshold)
