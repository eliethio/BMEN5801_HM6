import os
import random
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
import umap

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
RECORDS = ['201', '202', '203', '210', '219', '221']
SEQ_LEN = 360
HALF = SEQ_LEN // 2  # 180 samples before and 180 samples after beat mark
MAX_PER_CLASS_PER_REC = 250
BATCH_SIZE = 32
NUM_EPOCHS = 100
LATENT_DIM = 16
LEARNING_RATE = 0.001


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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


def extract_afib_and_normal_waveforms(records=RECORDS, max_per_class=MAX_PER_CLASS_PER_REC):
    """Extracts 360-sample normalized ECG windows for Normal ('N') and Atrial Fibrillation ('AFIB')."""
    x_list, y_list, rec_list = [], [], []
    summary_rows = []

    for rec in records:
        print(f"Loading MIT-BIH record {rec}...", flush=True)
        signal = wfdb.rdrecord(rec, pn_dir='mitdb', channels=[0]).p_signal[:, 0]
        ann = wfdb.rdann(rec, 'atr', pn_dir='mitdb')

        current_rhythm = 'N'
        candidates = {0: [], 1: []}  # 0: Normal ('N'), 1: 'AFIB'

        for sample, symbol, aux in zip(ann.sample, ann.symbol, ann.aux_note):
            aux_clean = aux.strip('\x00 ').strip()
            if aux_clean.startswith('('):
                current_rhythm = aux_clean[1:]

            if sample < HALF or sample + HALF > len(signal):
                continue

            # Beat-level normal contractions during normal sinus rhythm vs. beats during AFIB episodes
            if current_rhythm == 'AFIB' and symbol in {'N', 'L', 'R', 'A', 'a', 'J', 'S', 'e', 'j', '+'}:
                candidates[1].append(int(sample))
            elif current_rhythm == 'N' and symbol == 'N':
                candidates[0].append(int(sample))

        rng = np.random.default_rng(SEED + int(rec))
        kept_counts = {0: 0, 1: 0}

        for cls_label in [0, 1]:
            arr = candidates[cls_label]
            if len(arr) > max_per_class:
                ix = rng.choice(len(arr), max_per_class, replace=False)
                arr = [arr[i] for i in sorted(ix)]
            kept_counts[cls_label] = len(arr)

            for sample in arr:
                window = signal[sample - HALF:sample + HALF].astype(np.float32)
                med = np.median(window)
                scale = np.percentile(window, 95) - np.percentile(window, 5)
                window = np.clip((window - med) / max(scale, 1e-5), -3.0, 3.0)
                x_list.append(window)
                y_list.append(cls_label)
                rec_list.append(rec)

        summary_rows.append({
            'Record_ID': rec,
            'Available_N': len(candidates[0]),
            'Available_AFIB': len(candidates[1]),
            'Selected_N': kept_counts[0],
            'Selected_AFIB': kept_counts[1],
            'Total_Selected': kept_counts[0] + kept_counts[1],
            'Window_Samples': SEQ_LEN,
        })

    X = np.stack(x_list)
    y = np.asarray(y_list, dtype=int)
    ids = np.asarray(rec_list)
    return X, y, ids, pd.DataFrame(summary_rows)


class ECGAutoencoder(nn.Module):
    """1D Convolutional + Fully Connected Autoencoder for 360-sample ECG waveforms."""

    def __init__(self, seq_len: int = 360, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(seq_len, 180),
            nn.ReLU(),
            nn.Linear(180, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 180),
            nn.ReLU(),
            nn.Linear(180, seq_len),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def main():
    print("Starting Problem 3(a): ECG Autoencoder & UMAP Visualization...", flush=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    _, data_dir, figures_dir, tables_dir = resolve_paths()

    X, y, ids, summary_df = extract_afib_and_normal_waveforms(RECORDS, MAX_PER_CLASS_PER_REC)
    cache_path = os.path.join(data_dir, 'mitbih_prob3_afib.npz')
    np.savez(cache_path, X=X, y=y, ids=ids)

    table_path = os.path.join(tables_dir, 'problem_3a_dataset_summary.csv')
    summary_df.to_csv(table_path, index=False)

    print("\n=== Problem 3(a): MIT-BIH 'N' vs. 'AFIB' Dataset Summary (360 samples) ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    print(f"Total waveforms: {len(X)} | Class counts: {Counter(y.tolist())} (0='N', 1='AFIB')", flush=True)

    # Train Autoencoder across all normalized 'N' and 'AFIB' waveforms
    set_seed(SEED)
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)

    model = ECGAutoencoder(seq_len=SEQ_LEN, latent_dim=LATENT_DIM).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    loss_history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        total = 0
        for (x_batch,) in loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()
            x_hat, _ = model(x_batch)
            loss = criterion(x_hat, x_batch)
            loss.backward()
            optimizer.step()

            bs = x_batch.size(0)
            running_loss += loss.item() * bs
            total += bs

        epoch_mse = running_loss / total
        loss_history.append({'Epoch': epoch, 'MSE_Loss': epoch_mse})
        if epoch == 1 or epoch % 20 == 0:
            print(f"[AE] Epoch {epoch:3d}/{NUM_EPOCHS} | Reconstruction MSE Loss: {epoch_mse:.6f}", flush=True)

    # Extract latent vectors and reconstructions across all samples
    model.eval()
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        X_recon_t, Z_t = model(X_tensor)
        X_recon = X_recon_t.cpu().numpy()
        Z = Z_t.cpu().numpy()

    mse_overall = float(np.mean((X - X_recon) ** 2))
    mse_n = float(np.mean((X[y == 0] - X_recon[y == 0]) ** 2))
    mse_afib = float(np.mean((X[y == 1] - X_recon[y == 1]) ** 2))

    ae_summary_df = pd.DataFrame([{
        'Architecture': 'MLP Autoencoder (360->180->64->16->64->180->360)',
        'Latent_Dim': LATENT_DIM,
        'Trainable_Params': num_params,
        'Epochs': NUM_EPOCHS,
        'Initial_Ep1_MSE': round(float(loss_history[0]['MSE_Loss']), 6),
        'Final_Overall_MSE': round(mse_overall, 6),
        'Final_Normal_N_MSE': round(mse_n, 6),
        'Final_AFIB_MSE': round(mse_afib, 6),
    }])
    ae_summary_df.to_csv(os.path.join(tables_dir, 'problem_3a_ae_summary.csv'), index=False)
    print("\n=== Problem 3(a): Autoencoder Reconstruction Summary ===", flush=True)
    print(ae_summary_df.to_string(index=False), flush=True)

    # Compute 2D UMAP embedding of the 16D latent space
    reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=SEED)
    Z_umap = reducer.fit_transform(Z)

    umap_df = pd.DataFrame({
        'UMAP_1': Z_umap[:, 0],
        'UMAP_2': Z_umap[:, 1],
        'Label': y,
        'Class_Name': ['Normal (N)' if lbl == 0 else 'AFIB' for lbl in y],
        'Record_ID': ids,
    })
    umap_df.to_csv(os.path.join(tables_dir, 'problem_3a_umap_coordinates.csv'), index=False)

    # Figure 3a-1: UMAP 2D Latent Space Visualization ('N' vs. 'AFIB')
    fig_u, ax_u = plt.subplots(figsize=(8.0, 6.2))
    mask_n = (y == 0)
    mask_afib = (y == 1)

    ax_u.scatter(
        Z_umap[mask_n, 0], Z_umap[mask_n, 1],
        c='#1E3A5F', marker='o', s=24, alpha=0.72, edgecolors='none',
        label=f"Normal ('N', n = {mask_n.sum()})"
    )
    ax_u.scatter(
        Z_umap[mask_afib, 0], Z_umap[mask_afib, 1],
        c='#D97706', marker='^', s=28, alpha=0.78, edgecolors='none',
        label=f"Atrial Fibrillation ('AFIB', n = {mask_afib.sum()})"
    )

    ax_u.set_title(
        "Problem 3(a): 2D UMAP Projection of Autoencoder Latent Space ('N' vs. 'AFIB')",
        fontsize=11.5,
        fontweight='bold',
    )
    ax_u.set_xlabel("UMAP Dimension 1", fontsize=10)
    ax_u.set_ylabel("UMAP Dimension 2", fontsize=10)
    ax_u.legend(loc='best', fontsize=9.5, frameon=True)
    ax_u.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    umap_fig_path = os.path.join(figures_dir, 'problem_3a_umap_latent.png')
    plt.savefig(umap_fig_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Figure 3a-2: Training Loss & Sample Reconstructions ('N' and 'AFIB')
    fig_r, axes_r = plt.subplots(1, 3, figsize=(15.5, 4.2))
    hist_df = pd.DataFrame(loss_history)

    axes_r[0].plot(hist_df['Epoch'], hist_df['MSE_Loss'], color='#1E3A5F', linewidth=2)
    axes_r[0].set_title('Autoencoder Training MSE Loss (100 Epochs)', fontsize=10.5, fontweight='bold')
    axes_r[0].set_xlabel('Epoch')
    axes_r[0].set_ylabel('MSE Loss')
    axes_r[0].grid(True, linestyle=':', alpha=0.6)

    idx_n = int(np.where(y == 0)[0][0])
    idx_a = int(np.where(y == 1)[0][0])
    t_axis = np.arange(SEQ_LEN)

    axes_r[1].plot(t_axis, X[idx_n], color='#1E3A5F', linewidth=1.6, label='Original (N)')
    axes_r[1].plot(t_axis, X_recon[idx_n], color='#059669', linestyle='--', linewidth=1.6, label='Reconstructed')
    axes_r[1].set_title(f"Normal ('N') Reconstruction (Rec {ids[idx_n]})", fontsize=10.5, fontweight='bold')
    axes_r[1].set_xlabel('Sample Index (0–359)')
    axes_r[1].set_ylabel('Normalized Amplitude')
    axes_r[1].legend(fontsize=8.5)
    axes_r[1].grid(True, linestyle=':', alpha=0.6)

    axes_r[2].plot(t_axis, X[idx_a], color='#D97706', linewidth=1.6, label='Original (AFIB)')
    axes_r[2].plot(t_axis, X_recon[idx_a], color='#7C3AED', linestyle='--', linewidth=1.6, label='Reconstructed')
    axes_r[2].set_title(f"AFIB Reconstruction (Rec {ids[idx_a]})", fontsize=10.5, fontweight='bold')
    axes_r[2].set_xlabel('Sample Index (0–359)')
    axes_r[2].legend(fontsize=8.5)
    axes_r[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    recon_fig_path = os.path.join(figures_dir, 'problem_3a_ae_reconstructions.png')
    plt.savefig(recon_fig_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved tables to: {tables_dir}", flush=True)
    print(f"Saved figures to: {figures_dir}", flush=True)


main()