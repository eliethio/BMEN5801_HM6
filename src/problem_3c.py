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
NOISE_DIM = 32
BATCH_SIZE = 32
NUM_EPOCHS = 200
LR_G = 0.0002
LR_D = 0.0002
BETAS = (0.5, 0.999)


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


class ECGGenerator(nn.Module):
    """1D Convolutional + Linear Generator mapping z ~ N(0, I) to 360-sample ECG waveforms in [-3, 3]."""

    def __init__(self, noise_dim: int = 32, seq_len: int = 360):
        super().__init__()
        # Project latent noise to 45 temporal steps x 64 channels, then upsample 45 -> 90 -> 180 -> 360
        self.fc = nn.Sequential(
            nn.Linear(noise_dim, 64 * 45),
            nn.BatchNorm1d(64 * 45),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv_blocks = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),  # 90
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),  # 180
            nn.Conv1d(64, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2, mode='linear', align_corners=False),  # 360
            nn.Conv1d(32, 16, kernel_size=5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(16, 1, kernel_size=3, padding=1),
            nn.Tanh(),  # Scaled by 3.0 in forward() to match [-3, 3] normalization range
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(z.size(0), 64, 45)
        out = 3.0 * self.conv_blocks(h).squeeze(1)
        return out


class ECGDiscriminator(nn.Module):
    """1D Convolutional Discriminator distinguishing real vs. synthetic 360-sample AFIB waveforms."""

    def __init__(self, seq_len: int = 360):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, stride=2, padding=2),   # 360 -> 180
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),

            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),  # 180 -> 90
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),

            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2), # 90 -> 45
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.2),

            nn.Flatten(),
            nn.Linear(128 * 45, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.unsqueeze(1)).squeeze(-1)


def compute_high_freq_roughness(waveforms: np.ndarray) -> float:
    """Mean absolute first-difference |x[t+1] - x[t]| quantifying local high-frequency texture."""
    return float(np.mean(np.abs(np.diff(waveforms, axis=1))))


def main():
    print("Starting Problem 3(c): Simple GAN for Synthetic AFIB ECG Generation...", flush=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    cache_path = os.path.join(data_dir, 'mitbih_prob3_afib.npz')
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cached dataset not found at {cache_path}. Run src/problem_3a.py first.")

    data = np.load(cache_path)
    X_all, y_all, ids_all = data['X'], data['y'], data['ids']

    # Subset strictly to AFIB cases (label == 1)
    afib_mask = (y_all == 1)
    X_afib = X_all[afib_mask]
    ids_afib = ids_all[afib_mask]
    print(f"Loaded AFIB waveforms: {X_afib.shape}", flush=True)

    set_seed(SEED)
    dataset = TensorDataset(torch.tensor(X_afib, dtype=torch.float32))
    generator_dl = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator_dl)

    G = ECGGenerator(noise_dim=NOISE_DIM, seq_len=SEQ_LEN).to(device)
    D = ECGDiscriminator(seq_len=SEQ_LEN).to(device)

    g_params = sum(p.numel() for p in G.parameters())
    d_params = sum(p.numel() for p in D.parameters())
    print(f"Generator params: {g_params:,} | Discriminator params: {d_params:,}", flush=True)

    criterion = nn.BCEWithLogitsLoss()
    opt_G = optim.Adam(G.parameters(), lr=LR_G, betas=BETAS)
    opt_D = optim.Adam(D.parameters(), lr=LR_D, betas=BETAS)

    history = []
    for epoch in range(1, NUM_EPOCHS + 1):
        G.train()
        D.train()
        d_loss_sum, g_loss_sum, d_real_prob_sum, d_fake_prob_sum, n_samples = 0.0, 0.0, 0.0, 0.0, 0

        for (real_x,) in loader:
            real_x = real_x.to(device)
            bs = real_x.size(0)

            # One-sided label smoothing (0.9 for real) stabilizes GAN discriminator gradients
            real_targets = torch.full((bs,), 0.9, device=device)
            fake_targets = torch.zeros((bs,), device=device)

            # 1. Train Discriminator
            opt_D.zero_grad()
            d_real_logits = D(real_x)
            loss_d_real = criterion(d_real_logits, real_targets)

            z = torch.randn(bs, NOISE_DIM, device=device)
            fake_x = G(z).detach()
            d_fake_logits = D(fake_x)
            loss_d_fake = criterion(d_fake_logits, fake_targets)

            loss_D = 0.5 * (loss_d_real + loss_d_fake)
            loss_D.backward()
            opt_D.step()

            # 2. Train Generator
            opt_G.zero_grad()
            z_g = torch.randn(bs, NOISE_DIM, device=device)
            gen_x = G(z_g)
            g_logits = D(gen_x)
            loss_G = criterion(g_logits, torch.ones((bs,), device=device))
            loss_G.backward()
            opt_G.step()

            d_loss_sum += loss_D.item() * bs
            g_loss_sum += loss_G.item() * bs
            d_real_prob_sum += torch.sigmoid(d_real_logits).mean().item() * bs
            d_fake_prob_sum += torch.sigmoid(d_fake_logits).mean().item() * bs
            n_samples += bs

        history.append({
            'Epoch': epoch,
            'D_Loss': d_loss_sum / n_samples,
            'G_Loss': g_loss_sum / n_samples,
            'D_Prob_Real': d_real_prob_sum / n_samples,
            'D_Prob_Fake': d_fake_prob_sum / n_samples,
        })

        if epoch == 1 or epoch % 25 == 0:
            h = history[-1]
            print(
                f"[GAN] Epoch {epoch:3d}/{NUM_EPOCHS} | D Loss: {h['D_Loss']:.4f} | G Loss: {h['G_Loss']:.4f} | "
                f"D(real): {h['D_Prob_Real']:.3f}, D(fake): {h['D_Prob_Fake']:.3f}",
                flush=True,
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(tables_dir, 'problem_3c_gan_epoch_history.csv'), index=False)

    # Generate 5 synthetic AFIB waveforms from z ~ N(0, I)
    set_seed(SEED)
    G.eval()
    with torch.no_grad():
        z_sample = torch.randn(5, NOISE_DIM, device=device)
        gan_synth_afib = G(z_sample).cpu().numpy()

    # Use the exact same 5 real AFIB reference waveforms as Problem 3(b) for a fair comparison
    rng = np.random.default_rng(SEED)
    real_indices = []
    for rec in ['201', '202', '203', '210', '219']:
        rec_idxs = np.where(ids_afib == rec)[0]
        real_indices.append(int(rng.choice(rec_idxs)))
    real_afib_5 = X_afib[real_indices]

    summary_df = pd.DataFrame([{
        'Model': '1D Conv-GAN (G: 32->45x64->360x1; D: 360x1->45x128->1)',
        'Noise_Dim': NOISE_DIM,
        'Generator_Params': g_params,
        'Discriminator_Params': d_params,
        'Epochs': NUM_EPOCHS,
        'Ep1_D_Loss': round(float(hist_df.iloc[0]['D_Loss']), 4),
        'Ep1_G_Loss': round(float(hist_df.iloc[0]['G_Loss']), 4),
        'Ep200_D_Loss': round(float(hist_df.iloc[-1]['D_Loss']), 4),
        'Ep200_G_Loss': round(float(hist_df.iloc[-1]['G_Loss']), 4),
        'Ep200_D_Prob_Real': round(float(hist_df.iloc[-1]['D_Prob_Real']), 4),
        'Ep200_D_Prob_Fake': round(float(hist_df.iloc[-1]['D_Prob_Fake']), 4),
        'Real_AFIB_Mean_Amp': round(float(np.mean(real_afib_5)), 4),
        'GAN_Synth_Mean_Amp': round(float(np.mean(gan_synth_afib)), 4),
        'Real_AFIB_Std_Amp': round(float(np.std(real_afib_5)), 4),
        'GAN_Synth_Std_Amp': round(float(np.std(gan_synth_afib)), 4),
        'Real_AFIB_Roughness': round(compute_high_freq_roughness(real_afib_5), 4),
        'GAN_Synth_Roughness': round(compute_high_freq_roughness(gan_synth_afib), 4),
    }])
    summary_df.to_csv(os.path.join(tables_dir, 'problem_3c_gan_summary.csv'), index=False)

    print("\n=== Problem 3(c): GAN Training & Real vs. Synthetic AFIB Summary ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    wf_rows = []
    for i in range(5):
        wf_rows.append({
            'Sample_Pair': f"Pair {i + 1}",
            'Real_Record_ID': str(ids_afib[real_indices[i]]),
            'Real_Min': round(float(real_afib_5[i].min()), 4),
            'Real_Max': round(float(real_afib_5[i].max()), 4),
            'Real_Std': round(float(real_afib_5[i].std()), 4),
            'Real_Roughness': round(compute_high_freq_roughness(real_afib_5[i:i + 1]), 4),
            'GAN_Synth_Min': round(float(gan_synth_afib[i].min()), 4),
            'GAN_Synth_Max': round(float(gan_synth_afib[i].max()), 4),
            'GAN_Synth_Std': round(float(gan_synth_afib[i].std()), 4),
            'GAN_Synth_Roughness': round(compute_high_freq_roughness(gan_synth_afib[i:i + 1]), 4),
        })
    wf_df = pd.DataFrame(wf_rows)
    wf_df.to_csv(os.path.join(tables_dir, 'problem_3c_gan_waveform_stats.csv'), index=False)
    print("\n=== Problem 3(c): Individual Real vs. GAN Synthetic AFIB Waveform Statistics ===", flush=True)
    print(wf_df.to_string(index=False), flush=True)

    # Figure 3c-1: Generator and Discriminator Loss during Training
    fig_l, axes_l = plt.subplots(1, 2, figsize=(13, 4.6))
    axes_l[0].plot(hist_df['Epoch'], hist_df['D_Loss'], color='#1E3A5F', linewidth=2, label='Discriminator Loss (D)')
    axes_l[0].plot(hist_df['Epoch'], hist_df['G_Loss'], color='#D97706', linewidth=2, label='Generator Loss (G)')
    axes_l[0].set_title('GAN Generator & Discriminator Loss Across 200 Epochs', fontsize=11, fontweight='bold')
    axes_l[0].set_xlabel('Epoch')
    axes_l[0].set_ylabel('Binary Cross-Entropy Loss')
    axes_l[0].legend()
    axes_l[0].grid(True, linestyle=':', alpha=0.6)

    axes_l[1].plot(hist_df['Epoch'], hist_df['D_Prob_Real'], color='#059669', linewidth=2, label='Mean D(x_real)')
    axes_l[1].plot(hist_df['Epoch'], hist_df['D_Prob_Fake'], color='#DC2626', linewidth=2, label='Mean D(G(z))')
    axes_l[1].axhline(0.5, color='#6B7280', linestyle='--', linewidth=1.1, label='Nash Equilibrium (0.5)')
    axes_l[1].set_title('Discriminator Output Probabilities During Training', fontsize=11, fontweight='bold')
    axes_l[1].set_xlabel('Epoch')
    axes_l[1].set_ylabel('Predicted Real Probability')
    axes_l[1].set_ylim([0.0, 1.05])
    axes_l[1].legend()
    axes_l[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_3c_gan_training_losses.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Figure 3c-2: 5 Original AFIB Waveforms vs. 5 GAN-Generated Synthetic AFIB Waveforms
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
        ax_bot.plot(t_axis, gan_synth_afib[i], color='#059669', linewidth=1.5)
        ax_bot.axvline(SEQ_LEN // 2, color='#6B7280', linestyle='--', linewidth=1.0)
        ax_bot.set_title(f"GAN Synthetic AFIB #{i + 1}\n(z ~ N(0, I))", fontsize=9.8, fontweight='bold')
        ax_bot.set_xlabel("Sample Index (0–359)", fontsize=9.2)
        ax_bot.grid(True, linestyle=':', alpha=0.6)
        if i == 0:
            ax_bot.set_ylabel("Normalized Amplitude", fontsize=10)

    plt.suptitle(
        "Problem 3(c): Five Original AFIB ECG Waveforms vs. Five GAN-Generated Synthetic AFIB Waveforms",
        fontsize=12,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_3c_gan_synthetic_vs_real.png'), dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved tables to: {tables_dir}", flush=True)
    print(f"Saved figures to: {figures_dir}", flush=True)


main()