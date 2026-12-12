import os
import random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
import torch

# Exact starter code constants
FAST_RUN = True
SEED = 42

RECORD_SPLITS = {
    'train': ['106', '119', '200', '208', '210', '221'],
    'val': ['203', '228'],
    'test': ['205', '223', '233'],
}
HALF = 128  # each window contains 256 samples (~0.71 seconds at 360 Hz)
FS = 360.0  # MIT-BIH sampling frequency (Hz)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_paths():
    cwd = os.getcwd()
    base_dir = os.path.dirname(cwd) if os.path.basename(cwd) == 'src' else cwd

    data_dir = os.path.join(base_dir, 'data')
    src_dir = os.path.join(base_dir, 'src')
    figures_dir = os.path.join(base_dir, 'results', 'figures')
    tables_dir = os.path.join(base_dir, 'results', 'tables')

    for d in [data_dir, src_dir, figures_dir, tables_dir]:
        os.makedirs(d, exist_ok=True)

    return base_dir, data_dir, figures_dir, tables_dir


def get_ecg_split(records, max_per_record=700):
    """Exact starter code loader for MIT-BIH 'N' (0) and 'V' (1) beats."""
    xlist = []
    ylist = []
    ids = []

    for rec in records:
        print('Loading MIT-BIH', rec)
        signal = wfdb.rdrecord(rec, pn_dir='mitdb', channels=[0]).p_signal[:, 0]
        ann = wfdb.rdann(rec, 'atr', pn_dir='mitdb')
        selected = []
        for sample, symbol in zip(ann.sample, ann.symbol):
            if symbol not in {'N', 'V'} or sample < HALF or sample + HALF > len(signal):
                continue
            selected.append((int(sample), 0 if symbol == 'N' else 1))

        # Cap each class separately so a high-prevalence normal class does not crowd out V beats.
        rng = np.random.default_rng(SEED + int(rec))
        kept = []
        for cls in [0, 1]:
            arr = [pair for pair in selected if pair[1] == cls]
            if len(arr) > max_per_record // 2:
                ix = rng.choice(len(arr), max_per_record // 2, replace=False)
                arr = [arr[i] for i in sorted(ix)]
            kept.extend(arr)

        # Extract 128 samples on either side of the annotations ('N' or 'V')
        for sample, label in kept:
            window = signal[sample - HALF:sample + HALF].astype(np.float32)
            med = np.median(window)
            scale = np.percentile(window, 95) - np.percentile(window, 5)
            window = np.clip((window - med) / max(scale, 1e-5), -3, 3)
            xlist.append(window)
            ylist.append(label)
            ids.append(rec)

    return np.stack(xlist), np.asarray(ylist, dtype=int), np.asarray(ids)


def main():
    set_seed(SEED)
    _, data_dir, figures_dir, tables_dir = resolve_paths()

    ECG = {}
    max_per_rec = 400 if FAST_RUN else 1400
    summary_rows = []

    for split, rec_list in RECORD_SPLITS.items():
        ECG[split] = get_ecg_split(rec_list, max_per_record=max_per_rec)
        x, y, ids = ECG[split]
        counts = Counter(y.tolist())
        print(split, x.shape, 'class counts', counts, 'records', sorted(set(ids)))

        for rec in rec_list:
            rec_mask = (ids == rec)
            rec_y = y[rec_mask]
            summary_rows.append({
                'Split': split,
                'Record_ID': rec,
                'Total_Beats': int(rec_mask.sum()),
                'Normal_N_Count': int((rec_y == 0).sum()),
                'PVC_V_Count': int((rec_y == 1).sum()),
                'Window_Samples': x.shape[1],
            })

    # Verify strict subject-disjoint splits
    assert not (
        (set(ECG['train'][2]) & set(ECG['val'][2]))
        | (set(ECG['train'][2]) & set(ECG['test'][2]))
        | (set(ECG['val'][2]) & set(ECG['test'][2]))
    )

    # Save cached dataset splits for Problem 2(b) and 2(c)
    cache_path = os.path.join(data_dir, 'mitbih_prob2_splits.npz')
    np.savez(
        cache_path,
        X_train=ECG['train'][0], y_train=ECG['train'][1], ids_train=ECG['train'][2],
        X_val=ECG['val'][0], y_val=ECG['val'][1], ids_val=ECG['val'][2],
        X_test=ECG['test'][0], y_test=ECG['test'][1], ids_test=ECG['test'][2],
    )
    print(f"\nCached MIT-BIH splits to: {cache_path}")

    # Save dataset summary table
    summary_df = pd.DataFrame(summary_rows)
    table_path = os.path.join(tables_dir, 'problem_2a_dataset_summary.csv')
    summary_df.to_csv(table_path, index=False)
    print("\n=== Problem 2(a): MIT-BIH Record-Level Dataset Summary ===")
    print(summary_df.to_string(index=False))
    print(f"Saved table to: {table_path}")

    # Visualize 4 training beats for 'N' (top row) and 4 training beats for 'V' (bottom row)
    # Aligned with 128 samples before and 128 samples after the annotation mark (index 128)
    X_train, y_train, ids_train = ECG['train']
    n_examples = 4  # satisfies "at least three beats" for each class

    # Deterministically pick 4 examples from distinct training records
    rng_plot = np.random.default_rng(SEED)
    n_indices = np.where(y_train == 0)[0]
    v_indices = np.where(y_train == 1)[0]

    # Pick one beat each from the first 4 training records for clean diversity
    selected_n = []
    selected_v = []
    for rec in RECORD_SPLITS['train'][:n_examples]:
        rec_n = np.where((y_train == 0) & (ids_train == rec))[0]
        rec_v = np.where((y_train == 1) & (ids_train == rec))[0]
        selected_n.append(int(rng_plot.choice(rec_n)))
        selected_v.append(int(rng_plot.choice(rec_v)))

    sample_axis = np.arange(-HALF, HALF)  # -128 to +127 (0 = annotation mark)

    fig, axes = plt.subplots(2, n_examples, figsize=(15, 6.2), sharex=True, sharey=True)

    for col_idx, idx_n in enumerate(selected_n):
        ax = axes[0, col_idx]
        ax.plot(sample_axis, X_train[idx_n], color='#1E3A5F', linewidth=1.6, label='Normalized ECG')
        ax.axvline(0, color='#DC2626', linestyle='--', linewidth=1.3, label='Annotation Mark (0)')
        ax.set_title(f"Normal ('N') — Rec {ids_train[idx_n]} (Idx {idx_n})", fontsize=10, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        if col_idx == 0:
            ax.set_ylabel("Normalized Amplitude", fontsize=10)
            ax.legend(loc='upper right', fontsize=8)

    for col_idx, idx_v in enumerate(selected_v):
        ax = axes[1, col_idx]
        ax.plot(sample_axis, X_train[idx_v], color='#D97706', linewidth=1.6, label='Normalized ECG')
        ax.axvline(0, color='#DC2626', linestyle='--', linewidth=1.3, label='Annotation Mark (0)')
        ax.set_title(f"PVC ('V') — Rec {ids_train[idx_v]} (Idx {idx_v})", fontsize=10, fontweight='bold')
        ax.set_xlabel("Samples Relative to Annotation (128 before / 128 after)", fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.6)
        if col_idx == 0:
            ax.set_ylabel("Normalized Amplitude", fontsize=10)
            ax.legend(loc='upper right', fontsize=8)

    plt.suptitle(
        "Problem 2(a): Aligned Training ECG Waveforms for Normal ('N') vs. Premature Ventricular Complex ('V')",
        fontsize=12,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()

    fig_path = os.path.join(figures_dir, 'problem_2a_ecg_waveforms.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved figure to: {fig_path}")


if __name__ == '__main__':
    main()