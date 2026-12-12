import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
SEQ_LEN = 360
LATENT_DIM = 16
BATCH_SIZE = 32
NUM_EPOCHS = 150
LEARNING_RATE = 0.001
BETA_KL = 0.002  # KL weight balanced against per-sample MSE reconstruction loss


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


class ECGVAE(nn.Module):
    """Variational Autoencoder (VAE) for 360-sample AFIB ECG waveforms."""

    def __init__(self, seq_len: int = 360, latent_dim: int = 16):
        super().__init__()
        self.encoder_net = nn.Sequential(
            nn.Linear(seq_len, 180),
            nn.ReLU(),
            nn.Linear(180, 64),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        self.decoder_net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 180),
            nn.ReLU(),
            nn.Linear(180, seq_len),
        )

    def encode(self, x: torch.Tensor):
        h = self.encoder_net(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder_net(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z)
        return x_hat, mu, logvar


def vae_loss_function(x_hat: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta: float = BETA_KL):
    # Mean squared error per sample (averaged over features and batch)
    mse_loss = nn.functional.mse_loss(x_hat, x, reduction='mean')
    # Analytic KL divergence D_KL(q(z|x) || N(0, I)) averaged over latent dims and batch
    kl_div = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    total_loss = mse_loss + beta * kl_div
    return total_loss, mse_loss, kl_div


def compute_high_freq_roughness(waveforms: np.ndarray) -> float:
    """Mean absolute first-difference |x[t+1] - x[t]| quantifying local high-frequency texture."""
    return float(np.mean(np.abs(np.diff(waveforms, axis=1))))


def main():
    print("Starting Problem 3(b): Variational Autoencoder (VAE) for Synthetic AFIB...", flush=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    cache_path = os.path.join(data_dir, 'mitbih_prob3_afib.npz')
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cached dataset not found at {cache_path}. Please run src/problem_3a.py first.")

    data = np.load(cache_path)
    X_all, y_all, ids_all = data['X'], data['y'], data['ids']

    # Subset strictly to AFIB cases (label == 1)
    afib_mask = (y_all == 1)
    X_afib = X_all[afib_mask]
    ids_afib = ids_all[afib_mask]
    print(f"Loaded AFIB waveforms: {X_afib.shape} across records {sorted(set(ids_afib.tolist()))}", flush=True)

    set_seed(SEED)
    dataset = TensorDataset(torch.tensor(X_afib, dtype=torch.float32))
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)

    model = ECGVAE(seq_len=SEQ_LEN, latent_dim=LATENT_DIM).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tot_l, mse_l, kl_l, n_samples = 0.0, 0.0, 0.0, 0

        for (x_batch,) in loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad()
            x_hat, mu, logvar = model(x_batch)
            loss, mse, kl = vae_loss_function(x_hat, x_batch, mu, logvar, beta=BETA_KL)
            loss.backward()
            optimizer.step()

            bs = x_batch.size(0)
            tot_l += loss.item() * bs
            mse_l += mse.item() * bs
            kl_l += kl.item() * bs
            n_samples += bs

        history.append({
            'Epoch': epoch,
            'Total_ELBO_Loss': tot_l / n_samples,
            'MSE_Loss': mse_l / n_samples,
            'KL_Divergence': kl_l / n_samples,
        })

        if epoch == 1 or epoch % 25 == 0:
            h = history[-1]
            print(
                f"[VAE] Epoch {epoch:3d}/{NUM_EPOCHS} | Total Loss: {h['Total_ELBO_Loss']:.6f} | "
                f"MSE: {h['MSE_Loss']:.6f} | KL: {h['KL_Divergence']:.6f}",
                flush=True,
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(tables_dir, 'problem_3b_vae_epoch_history.csv'), index=False)

    # Generate 5 synthetic AFIB waveforms by sampling z ~ N(0, I)
    set_seed(SEED)
    model.eval()
    with torch.no_grad():
        z_prior = torch.randn(5, LATENT_DIM, device=device)
        synth_afib = model.decode(z_prior).cpu().numpy()

    # Select 5 diverse real AFIB waveforms from distinct records for side-by-side comparison
    rng = np.random.default_rng(SEED)
    real_indices = []
    for rec in ['201', '202', '203', '210', '219']:
        rec_idxs = np.where(ids_afib == rec)[0]
        real_indices.append(int(rng.choice(rec_idxs)))
    real_afib_5 = X_afib[real_indices]

    # Save summary metrics comparing real vs. synthetic AFIB waveforms
    summary_df = pd.DataFrame([{
        'Model': 'ECGVAE (360->180->64->[mu,logvar:16]->64->180->360)',
        'Latent_Dim': LATENT_DIM,
        'Trainable_Params': num_params,
        'Beta_KL': BETA_KL,
        'Epochs': NUM_EPOCHS,
        'Ep1_Total_Loss': round(float(hist_df.iloc[0]['Total_ELBO_Loss']), 6),
        'Ep150_Total_Loss': round(float(hist_df.iloc[-1]['Total_ELBO_Loss']), 6),
        'Ep150_MSE_Loss': round(float(hist_df.iloc[-1]['MSE_Loss']), 6),
        'Ep150_KL_Div': round(float(hist_df.iloc[-1]['KL_Divergence']), 6),
        'Real_AFIB_Mean_Amp': round(float(np.mean(real_afib_5)), 4),
        'Synth_AFIB_Mean_Amp': round(float(np.mean(synth_afib)), 4),
        'Real_AFIB_Std_Amp': round(float(np.std(real_afib_5)), 4),
        'Synth_AFIB_Std_Amp': round(float(np.std(synth_afib)), 4),
        'Real_AFIB_Roughness': round(compute_high_freq_roughness(real_afib_5), 4),
        'Synth_AFIB_Roughness': round(compute_high_freq_roughness(synth_afib), 4),
    }])
    summary_df.to_csv(os.path.join(tables_dir, 'problem_3b_vae_summary.csv'), index=False)

    print("\n=== Problem 3(b): VAE Training & Real vs. Synthetic AFIB Summary ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    # Save per-waveform statistics for the 5 real vs. 5 synthetic AFIB examples
    wf_rows = []
    for i in range(5):
        wf_rows.append({
            'Sample_Pair': f"Pair {i + 1}",
            'Real_Record_ID': str(ids_afib[real_indices[i]]),
            'Real_Min': round(float(real_afib_5[i].min()), 4),
            'Real_Max': round(float(real_afib_5[i].max()), 4),
            'Real_Std': round(float(real_afib_5[i].std()), 4),
            'Real_Roughness': round(compute_high_freq_roughness(real_afib_5[i:i + 1]), 4),
            'VAE_Synth_Min': round(float(synth_afib[i].min()), 4),
            'VAE_Synth_Max': round(float(synth_afib[i].max()), 4),
            'VAE_Synth_Std': round(float(synth_afib[i].std()), 4),
            'VAE_Synth_Roughness': round(compute_high_freq_roughness(synth_afib[i:i + 1]), 4),
        })
    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(os.path.join(tables_dir, 'problem_3b_vae_waveform_stats.csv'), index=False)
    print("\n=== Problem 3(b): Individual Real vs. Synthetic AFIB Waveform Statistics ===", flush=True)
    print(wf_df.to_string(index=False), flush=True)

    # Figure 3b-1: VAE Training Curves (Total ELBO, MSE, KL Divergence)
    fig_c, axes_c = plt.subplots(1, 3, figsize=(15.5, 4.2))
    axes_c[0].plot(hist_df['Epoch'], hist_df['Total_ELBO_Loss'], color='#1E3A5F', linewidth=2)
    axes_c[0].set_title('VAE Total Objective (MSE + β·KL)', fontsize=10.5, fontweight='bold')
    axes_c[0].set_xlabel('Epoch')
    axes_c[0].set_ylabel('Total Loss')
    axes_c[0].grid(True, linestyle=':', alpha=0.6)

    axes_c[1].plot(hist_df['Epoch'], hist_df['MSE_Loss'], color='#059669', linewidth=2)
    axes_c[1].set_title('VAE Reconstruction Loss (MSE)', fontsize=10.5, fontweight='bold')
    axes_c[1].set_xlabel('Epoch')
    axes_c[1].set_ylabel('MSE Loss')
    axes_c[1].grid(True, linestyle=':', alpha=0.6)

    axes_c[2].plot(hist_df['Epoch'], hist_df['KL_Divergence'], color='#D97706', linewidth=2)
    axes_c[2].set_title('VAE KL Divergence D_KL(q(z|x) || N(0,I))', fontsize=10.5, fontweight='bold')
    axes_c[2].set_xlabel('Epoch')
    axes_c[2].set_ylabel('KL Divergence')
    axes_c[2].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_3b_vae_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Figure 3b-2: 5 Original AFIB Waveforms (top row) vs. 5 Synthetic VAE AFIB Waveforms (bottom row)
    t_axis = np.arange(SEQ_LEN)
    fig_w, axes_w = plt.subplots(2, 5, figsize=(17, 6.0), sharex=True, sharey=True)

    for i in range(5):
        ax_top = axes_w[0, i]
        ax_top.plot(t_axis, real_afib_5[i], color='#1E3A5F', linewidth=1.5)
        ax_top.axvline(SEQ_LEN // 2, color='#6B7280', linestyle='--', linewidth=1.0)
        ax_top.set_title(f"Original AFIB #{i + 1}\n(Record {ids_afib[real_indices[i]]})", fontsize=9.8, fontweight='bold')
        ax_top.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax_top.set_ylabel("Normalized Amplitude", fontsize=10)

        ax_bot = axes_w[1, i]
        ax_bot.plot(t_axis, synth_afib[i], color='#D97706', linewidth=1.6)
        ax_bot.axvline(SEQ_LEN // 2, color='#6B7280', linestyle='--', linewidth=1.0)
        ax_bot.set_title(f"VAE Synthetic AFIB #{i + 1}\n(z ~ N(0, I))", fontsize=9.8, fontweight='bold')
        ax_bot.set_xlabel("Sample Index (0–359)", fontsize=9.2)
        ax_bot.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax_bot.set_ylabel("Normalized Amplitude", fontsize=10)

    plt.suptitle(
        "Problem 3(b): Five Original AFIB ECG Waveforms vs. Five VAE-Generated Synthetic AFIB Waveforms",
        fontsize=12,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_3b_vae_synthetic_vs_real.png'), dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved tables to: {tables_dir}", flush=True)
    print(f"Saved figures to: {figures_dir}", flush=True)


main()