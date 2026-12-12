import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, f1_score, confusion_matrix

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

SEED = 42
BATCH_SIZE = 32
NUM_EPOCHS = 100
HIDDEN_SIZE = 64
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


class SequenceClassifier(nn.Module):
    """Single-layer RNN or LSTM sequence classifier operating on (B, 256, 1) ECG waveforms."""

    def __init__(self, rnn_type: str = 'RNN', input_size: int = 1, hidden_size: int = 64):
        super().__init__()
        self.rnn_type = rnn_type.upper()
        if self.rnn_type == 'RNN':
            self.rnn = nn.RNN(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                nonlinearity='tanh',
                batch_first=True,
            )
        elif self.rnn_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                batch_first=True,
            )
        else:
            raise ValueError(f"Unsupported rnn_type: {rnn_type}")

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len=256, input_size=1)
        if self.rnn_type == 'LSTM':
            _, (h_n, _) = self.rnn(x)
        else:
            _, h_n = self.rnn(x)
        # h_n shape: (1, batch, hidden_size) -> squeeze to (batch, hidden_size)
        last_hidden = h_n[-1]
        logits = self.fc(last_hidden).squeeze(-1)
        return logits


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            bs = x_batch.size(0)
            total_loss += loss.item() * bs
            total_samples += bs

            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_targets.extend(y_batch.cpu().numpy())

    all_probs = np.asarray(all_probs)
    all_targets = np.asarray(all_targets, dtype=int)
    avg_loss = total_loss / total_samples
    auroc = roc_auc_score(all_targets, all_probs)
    preds = (all_probs >= 0.5).astype(int)
    acc = accuracy_score(all_targets, preds)
    f1 = f1_score(all_targets, preds)

    return {
        'loss': avg_loss,
        'auroc': auroc,
        'acc': acc,
        'f1': f1,
        'probs': all_probs,
        'targets': all_targets,
    }


def train_sequence_model(
    rnn_type: str,
    train_dataset: TensorDataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
):
    set_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=generator)

    model = SequenceClassifier(rnn_type=rnn_type, input_size=1, hidden_size=HIDDEN_SIZE).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\n--- Training {rnn_type} (hidden_size={HIDDEN_SIZE}, trainable params={num_params:,}) ---")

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
        train_probs = []
        train_targets = []

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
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
        val_metrics = evaluate_model(model, val_loader, criterion, device)

        if val_metrics['auroc'] > best_val_auroc:
            best_val_auroc = val_metrics['auroc']
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append({
            'Epoch': epoch,
            'Model': rnn_type,
            'Train_Loss': train_loss,
            'Train_AUROC': train_auroc,
            'Val_Loss': val_metrics['loss'],
            'Val_AUROC': val_metrics['auroc'],
            'Val_Acc': val_metrics['acc'],
        })

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"[{rnn_type}] Epoch {epoch:3d}/{NUM_EPOCHS} | "
                f"Train Loss: {train_loss:.4f}, Train AUROC: {train_auroc:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f}, Val AUROC: {val_metrics['auroc']:.4f}"
            )

    # Evaluate final Epoch 100 weights and best validation-AUROC checkpoint on test set
    final_test = evaluate_model(model, test_loader, criterion, device)

    model.load_state_dict(best_state)
    best_ckpt_test = evaluate_model(model, test_loader, criterion, device)

    print(
        f"[{rnn_type}] Best Val AUROC: {best_val_auroc:.4f} at Epoch {best_epoch} "
        f"(Checkpoint Test AUROC: {best_ckpt_test['auroc']:.4f}, Test Acc: {best_ckpt_test['acc']:.4f})"
    )
    print(
        f"[{rnn_type}] Final Ep 100 Test AUROC: {final_test['auroc']:.4f}, "
        f"Test Acc: {final_test['acc']:.4f}, Test F1: {final_test['f1']:.4f}"
    )

    return pd.DataFrame(history), num_params, best_epoch, best_val_auroc, best_ckpt_test, final_test


def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    cache_path = os.path.join(data_dir, 'mitbih_prob2_splits.npz')

    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"Cached dataset not found at {cache_path}. Please run src/problem_2a.py first."
        )

    data = np.load(cache_path)
    # Reshape (N, 256) -> (N, 256, 1) for recurrent sequence input
    X_train = torch.tensor(data['X_train'], dtype=torch.float32).unsqueeze(-1)
    y_train = torch.tensor(data['y_train'], dtype=torch.float32)

    X_val = torch.tensor(data['X_val'], dtype=torch.float32).unsqueeze(-1)
    y_val = torch.tensor(data['y_val'], dtype=torch.float32)

    X_test = torch.tensor(data['X_test'], dtype=torch.float32).unsqueeze(-1)
    y_test = torch.tensor(data['y_test'], dtype=torch.float32)

    print(f"Loaded shapes -> Train: {tuple(X_train.shape)}, Val: {tuple(X_val.shape)}, Test: {tuple(X_test.shape)}")

    train_dataset = TensorDataset(X_train, y_train)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    results = {}
    summary_rows = []

    for model_name in ['RNN', 'LSTM']:
        hist_df, num_params, best_ep, best_val_auc, best_ckpt_test, final_test = train_sequence_model(
            rnn_type=model_name,
            train_dataset=train_dataset,
            val_loader=val_loader,
            test_loader=test_loader,
            device=device,
        )
        results[model_name] = {
            'hist': hist_df,
            'best_ckpt_test': best_ckpt_test,
            'final_test': final_test,
        }

        cm_final = confusion_matrix(final_test['targets'], (final_test['probs'] >= 0.5).astype(int))
        tn, fp, fn, tp = cm_final.ravel()

        summary_rows.append({
            'Model': model_name,
            'Hidden_Size': HIDDEN_SIZE,
            'Trainable_Params': num_params,
            'Best_Val_AUROC': round(float(best_val_auc), 4),
            'Best_Val_Epoch': int(best_ep),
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
        })

    # Save tables
    all_hist_df = pd.concat([results['RNN']['hist'], results['LSTM']['hist']], ignore_index=True)
    hist_csv_path = os.path.join(tables_dir, 'problem_2b_epoch_history.csv')
    all_hist_df.to_csv(hist_csv_path, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = os.path.join(tables_dir, 'problem_2b_model_comparison.csv')
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n=== Problem 2(b): Simple RNN vs. LSTM Performance Comparison ===")
    print(summary_df.to_string(index=False))

    # Figure 2b-1: Training & Validation AUROC and Loss over 100 epochs
    rnn_h = results['RNN']['hist']
    lstm_h = results['LSTM']['hist']

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    axes[0].plot(rnn_h['Epoch'], rnn_h['Train_AUROC'], '--', color='#D97706', alpha=0.75, linewidth=1.6, label='RNN Train AUROC')
    axes[0].plot(rnn_h['Epoch'], rnn_h['Val_AUROC'], '-', color='#D97706', linewidth=2.2, label='RNN Val AUROC')
    axes[0].plot(lstm_h['Epoch'], lstm_h['Train_AUROC'], '--', color='#1E3A5F', alpha=0.75, linewidth=1.6, label='LSTM Train AUROC')
    axes[0].plot(lstm_h['Epoch'], lstm_h['Val_AUROC'], '-', color='#1E3A5F', linewidth=2.2, label='LSTM Val AUROC')
    axes[0].set_title('RNN vs. LSTM AUROC Across 100 Epochs', fontsize=11.5, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=10)
    axes[0].set_ylabel('AUROC', fontsize=10)
    axes[0].set_ylim([0.45, 1.02])
    axes[0].legend(loc='lower right', fontsize=9)
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(rnn_h['Epoch'], rnn_h['Train_Loss'], '--', color='#D97706', alpha=0.75, linewidth=1.6, label='RNN Train Loss')
    axes[1].plot(rnn_h['Epoch'], rnn_h['Val_Loss'], '-', color='#D97706', linewidth=2.2, label='RNN Val Loss')
    axes[1].plot(lstm_h['Epoch'], lstm_h['Train_Loss'], '--', color='#1E3A5F', alpha=0.75, linewidth=1.6, label='LSTM Train Loss')
    axes[1].plot(lstm_h['Epoch'], lstm_h['Val_Loss'], '-', color='#1E3A5F', linewidth=2.2, label='LSTM Val Loss')
    axes[1].set_title('RNN vs. LSTM BCE Loss Across 100 Epochs', fontsize=11.5, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=10)
    axes[1].set_ylabel('Binary Cross-Entropy Loss', fontsize=10)
    axes[1].legend(loc='upper right', fontsize=9)
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    fig1_path = os.path.join(figures_dir, 'problem_2b_auroc_comparison.png')
    plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Figure 2b-2: Held-Out Test Set ROC Curves (Final Epoch 100 & Best Validation Checkpoint)
    fig_roc, ax_roc = plt.subplots(figsize=(6.8, 5.6))

    for m_name, col in [('LSTM', '#1E3A5F'), ('RNN', '#D97706')]:
        fin = results[m_name]['final_test']
        fpr_f, tpr_f, _ = roc_curve(fin['targets'], fin['probs'])
        ax_roc.plot(
            fpr_f, tpr_f, color=col, linewidth=2.2,
            label=f"{m_name} Final Ep 100 (Test AUROC = {fin['auroc']:.4f})"
        )

        best_c = results[m_name]['best_ckpt_test']
        fpr_b, tpr_b, _ = roc_curve(best_c['targets'], best_c['probs'])
        ax_roc.plot(
            fpr_b, tpr_b, color=col, linestyle='--', linewidth=1.6, alpha=0.85,
            label=f"{m_name} Best Val Ckpt (Test AUROC = {best_c['auroc']:.4f})"
        )

    ax_roc.plot([0, 1], [0, 1], 'k:', linewidth=1.2, label='Random Classifier (AUROC = 0.5000)')
    ax_roc.set_title('Held-Out Test Set ROC Curves: RNN vs. LSTM (N = 1,071)', fontsize=11.5, fontweight='bold')
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=10)
    ax_roc.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=10)
    ax_roc.legend(loc='lower right', fontsize=8.8)
    ax_roc.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    fig2_path = os.path.join(figures_dir, 'problem_2b_roc_curves.png')
    plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved tables to: {tables_dir}")
    print(f"Saved figures to: {figures_dir}")


if __name__ == '__main__':
    main()