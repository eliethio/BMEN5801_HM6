import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 100
HIDDEN_SIZE = 64
LEARNING_RATE = 0.001
HALF = 128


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


class AttentionLSTM(nn.Module):
    """LSTM sequence classifier with trainable additive attention pooling over all time steps."""

    def __init__(self, input_size: int = 1, hidden_size: int = 64, attn_dim: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.attn_proj = nn.Linear(hidden_size, attn_dim)
        self.attn_score = nn.Linear(attn_dim, 1, bias=False)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor):
        hidden_seq, _ = self.lstm(x)  # (batch, 256, hidden_size)
        scores = self.attn_score(torch.tanh(self.attn_proj(hidden_seq))).squeeze(-1)  # (batch, 256)
        attn_weights = torch.softmax(scores, dim=1)  # (batch, 256)
        context = torch.bmm(attn_weights.unsqueeze(1), hidden_seq).squeeze(1)  # (batch, hidden_size)
        logits = self.fc(context).squeeze(-1)  # (batch,)
        return logits, attn_weights


def evaluate_attention_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs = []
    all_targets = []
    all_attn = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits, attn_weights = model(x_batch)
            loss = criterion(logits, y_batch)

            bs = x_batch.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            all_attn.append(attn_weights.cpu().numpy())

    all_probs = np.asarray(all_probs)
    all_targets = np.asarray(all_targets, dtype=int)
    all_attn = np.concatenate(all_attn, axis=0)
    preds = (all_probs >= 0.5).astype(int)

    return {
        'loss': total_loss / total_samples,
        'auroc': roc_auc_score(all_targets, all_probs),
        'acc': accuracy_score(all_targets, preds),
        'f1': f1_score(all_targets, preds),
        'probs': all_probs,
        'preds': preds,
        'targets': all_targets,
        'attn': all_attn,
    }


def map_sample_to_ecg_region(rel_sample: int) -> str:
    if rel_sample < -35:
        return "Pre-QRS / P-wave region"
    elif -35 <= rel_sample <= 35:
        return "QRS complex (R-peak annotation region)"
    else:
        return "ST-segment / T-wave repolarization region"


def main():
    print("Starting Problem 2(c): Attention-LSTM...", flush=True)
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}", flush=True)

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    cache_path = os.path.join(data_dir, 'mitbih_prob2_splits.npz')
    if not os.path.exists(cache_path):
        raise FileNotFoundError(f"Cached dataset not found at {cache_path}. Run src/problem_2a.py first.")

    data = np.load(cache_path)
    X_train_np, y_train_np = data['X_train'], data['y_train']
    X_val_np, y_val_np = data['X_val'], data['y_val']
    X_test_np, y_test_np, ids_test = data['X_test'], data['y_test'], data['ids_test']

    X_train = torch.tensor(X_train_np, dtype=torch.float32).unsqueeze(-1)
    y_train = torch.tensor(y_train_np, dtype=torch.float32)
    X_val = torch.tensor(X_val_np, dtype=torch.float32).unsqueeze(-1)
    y_val = torch.tensor(y_val_np, dtype=torch.float32)
    X_test = torch.tensor(X_test_np, dtype=torch.float32).unsqueeze(-1)
    y_test = torch.tensor(y_test_np, dtype=torch.float32)

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    set_seed(SEED)
    model = AttentionLSTM(input_size=1, hidden_size=HIDDEN_SIZE, attn_dim=32).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Attention-LSTM trainable parameters: {num_params:,}", flush=True)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_val_auroc = -1.0
    best_epoch = -1
    best_state = None

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_total = 0
        train_probs, train_targets = [], []

        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            bs = x_batch.size(0)
            running_loss += loss.item() * bs
            running_total += bs
            train_probs.extend(torch.sigmoid(logits).detach().cpu().numpy())
            train_targets.extend(y_batch.detach().cpu().numpy())

        train_loss = running_loss / running_total
        train_auroc = roc_auc_score(np.asarray(train_targets, dtype=int), np.asarray(train_probs))
        val_res = evaluate_attention_model(model, val_loader, criterion, device)

        if val_res['auroc'] > best_val_auroc:
            best_val_auroc = val_res['auroc']
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            'Epoch': epoch,
            'Train_Loss': train_loss,
            'Train_AUROC': train_auroc,
            'Val_Loss': val_res['loss'],
            'Val_AUROC': val_res['auroc'],
            'Val_Acc': val_res['acc'],
        })

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"[Attn-LSTM] Epoch {epoch:3d}/{NUM_EPOCHS} | "
                f"Train Loss: {train_loss:.4f}, Train AUROC: {train_auroc:.4f} | "
                f"Val Loss: {val_res['loss']:.4f}, Val AUROC: {val_res['auroc']:.4f}",
                flush=True,
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(tables_dir, 'problem_2c_epoch_history.csv'), index=False)

    final_test = evaluate_attention_model(model, test_loader, criterion, device)

    best_model = AttentionLSTM(input_size=1, hidden_size=HIDDEN_SIZE, attn_dim=32).to(device)
    best_model.load_state_dict(best_state)
    best_ckpt_test = evaluate_attention_model(best_model, test_loader, criterion, device)

    cm_final = confusion_matrix(final_test['targets'], final_test['preds'])
    tn, fp, fn, tp = cm_final.ravel()

    summary_df = pd.DataFrame([{
        'Model': 'Attention-LSTM',
        'Hidden_Size': HIDDEN_SIZE,
        'Trainable_Params': num_params,
        'Best_Val_AUROC': round(float(best_val_auroc), 4),
        'Best_Val_Epoch': int(best_epoch),
        'Best_Ckpt_Test_AUROC': round(float(best_ckpt_test['auroc']), 4),
        'Best_Ckpt_Test_Acc': round(float(best_ckpt_test['acc']), 4),
        'Final_Ep100_Val_AUROC': round(float(hist_df.iloc[-1]['Val_AUROC']), 4),
        'Final_Ep100_Test_AUROC': round(float(final_test['auroc']), 4),
        'Final_Ep100_Test_Acc': round(float(final_test['acc']), 4),
        'Final_Ep100_Test_F1': round(float(final_test['f1']), 4),
        'Test_TN': int(tn),
        'Test_FP': int(fp),
        'Test_FN': int(fn),
        'Test_TP': int(tp),
    }])
    summary_df.to_csv(os.path.join(tables_dir, 'problem_2c_attention_summary.csv'), index=False)

    print("\n=== Problem 2(c): Attention-LSTM Performance Summary ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)

    # Plot training & validation curves
    fig_c, axes_c = plt.subplots(1, 2, figsize=(13, 4.6))
    axes_c[0].plot(hist_df['Epoch'], hist_df['Train_AUROC'], label='Train AUROC', linewidth=2, color='#1E3A5F')
    axes_c[0].plot(hist_df['Epoch'], hist_df['Val_AUROC'], label='Validation AUROC', linewidth=2, color='#059669')
    axes_c[0].set_title('Attention-LSTM AUROC Across 100 Epochs', fontsize=11, fontweight='bold')
    axes_c[0].set_xlabel('Epoch')
    axes_c[0].set_ylabel('AUROC')
    axes_c[0].set_ylim([0.45, 1.02])
    axes_c[0].legend()
    axes_c[0].grid(True, linestyle=':', alpha=0.6)

    axes_c[1].plot(hist_df['Epoch'], hist_df['Train_Loss'], label='Train BCE Loss', linewidth=2, color='#1E3A5F')
    axes_c[1].plot(hist_df['Epoch'], hist_df['Val_Loss'], label='Validation BCE Loss', linewidth=2, color='#D97706')
    axes_c[1].set_title('Attention-LSTM Loss Across 100 Epochs', fontsize=11, fontweight='bold')
    axes_c[1].set_xlabel('Epoch')
    axes_c[1].set_ylabel('Binary Cross-Entropy Loss')
    axes_c[1].legend()
    axes_c[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_2c_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Select 3 test beats:
    # 1) Correctly classified Normal ('N', true=0, pred=0)
    # 2) Correctly classified PVC ('V', true=1, pred=1)
    # 3) Incorrectly classified beat (true != pred)
    targets = final_test['targets']
    preds = final_test['preds']
    probs = final_test['probs']
    attn_all = final_test['attn']

    correct_n_idxs = np.where((targets == 0) & (preds == 0))[0]
    correct_v_idxs = np.where((targets == 1) & (preds == 1))[0]
    incorrect_idxs = np.where(targets != preds)[0]

    idx_correct_n = int(correct_n_idxs[np.argmin(probs[correct_n_idxs])])
    idx_correct_v = int(correct_v_idxs[np.argmax(probs[correct_v_idxs])])
    idx_incorrect = int(incorrect_idxs[0])

    selected_cases = [
        ("Correct Normal ('N')", idx_correct_n, '#1E3A5F'),
        ("Correct PVC ('V')", idx_correct_v, '#059669'),
        ("Misclassified Beat", idx_incorrect, '#DC2626'),
    ]

    sample_axis = np.arange(-HALF, HALF)  # -128 to +127 (0 = R-peak annotation)
    case_rows = []

    fig, axes = plt.subplots(2, 3, figsize=(16, 6.8), sharex=True)

    for col_idx, (case_title, test_i, line_col) in enumerate(selected_cases):
        ecg_wave = X_test_np[test_i]
        attn_w = attn_all[test_i]
        true_lbl = 'N' if targets[test_i] == 0 else 'V'
        pred_lbl = 'N' if preds[test_i] == 0 else 'V'
        prob_v = float(probs[test_i])
        rec_id = str(ids_test[test_i])

        pre_qrs_mass = float(attn_w[:93].sum())      # samples -128 to -36 (P-wave / baseline)
        qrs_mass = float(attn_w[93:164].sum())       # samples -35 to +35 (QRS complex)
        stt_mass = float(attn_w[164:].sum())         # samples +36 to +127 (ST-T wave)

        peak_idx = int(np.argmax(attn_w))
        peak_rel_sample = int(sample_axis[peak_idx])
        peak_weight = float(attn_w[peak_idx])

        top_k_idx = np.argsort(attn_w)[-20:]
        top_rel_min = int(sample_axis[top_k_idx.min()])
        top_rel_max = int(sample_axis[top_k_idx.max()])
        top20_mass = float(attn_w[top_k_idx].sum())

        case_rows.append({
            'Case': case_title,
            'Test_Index': test_i,
            'Record_ID': rec_id,
            'True_Class': true_lbl,
            'Predicted_Class': pred_lbl,
            'Pred_Prob_V': round(prob_v, 4),
            'Peak_Attn_Sample_Rel': peak_rel_sample,
            'Peak_Attn_Weight': round(peak_weight, 4),
            'Primary_Focus_Region': map_sample_to_ecg_region(peak_rel_sample),
            'Top20_Samples_Range_Rel': f"[{top_rel_min}, {top_rel_max}]",
            'Top20_Cumulative_Attn': round(top20_mass, 4),
            'PreQRS_Attn_Share': round(pre_qrs_mass, 4),
            'QRS_Attn_Share': round(qrs_mass, 4),
            'STT_Attn_Share': round(stt_mass, 4),
        })

        ax_top = axes[0, col_idx]
        ax_top.plot(sample_axis, ecg_wave, color=line_col, linewidth=1.7)
        ax_top.axvline(0, color='#6B7280', linestyle='--', linewidth=1.2, label='Annotation Mark (0)')
        ax_top.axvline(peak_rel_sample, color='#D97706', linestyle=':', linewidth=1.5, label=f'Peak Attn ({peak_rel_sample})')
        ax_top.set_title(
            f"{case_title}\nRec {rec_id} | True: '{true_lbl}', Pred: '{pred_lbl}' (P(V)={prob_v:.3f})",
            fontsize=10,
            fontweight='bold',
        )
        ax_top.grid(True, linestyle=':', alpha=0.6)
        ax_top.legend(loc='upper right', fontsize=8)
        if col_idx == 0:
            ax_top.set_ylabel("Normalized ECG Amplitude", fontsize=10)

        ax_bot = axes[1, col_idx]
        ax_bot.fill_between(sample_axis, 0, attn_w, color=line_col, alpha=0.25)
        ax_bot.plot(sample_axis, attn_w, color=line_col, linewidth=1.7)
        ax_bot.axvline(0, color='#6B7280', linestyle='--', linewidth=1.2)
        ax_bot.axvline(peak_rel_sample, color='#D97706', linestyle=':', linewidth=1.5)
        ax_bot.set_title(
            f"Attention Weights (Peak = {peak_weight:.4f} at sample {peak_rel_sample})",
            fontsize=9.5,
        )
        ax_bot.set_xlabel("Samples Relative to Annotation (-128 to +127)", fontsize=9.5)
        ax_bot.grid(True, linestyle=':', alpha=0.6)
        if col_idx == 0:
            ax_bot.set_ylabel("Attention Weight (α_t)", fontsize=10)

    plt.suptitle(
        "Problem 2(c): ECG Waveforms and Learned Attention Weights for Correct ('N', 'V') and Misclassified Test Beats",
        fontsize=12,
        fontweight='bold',
        y=1.02,
    )
    plt.tight_layout()
    fig_attn_path = os.path.join(figures_dir, 'problem_2c_attention_beats.png')
    plt.savefig(fig_attn_path, dpi=300, bbox_inches='tight')
    plt.show()

    cases_df = pd.DataFrame(case_rows)
    cases_csv_path = os.path.join(tables_dir, 'problem_2c_attention_examples.csv')
    cases_df.to_csv(cases_csv_path, index=False)

    print("\n=== Problem 2(c): Quantitative Attention Localization Across Selected Beats ===", flush=True)
    print(cases_df.to_string(index=False), flush=True)
    print(f"\nSaved tables to: {tables_dir}", flush=True)
    print(f"Saved figures to: {figures_dir}", flush=True)


main()