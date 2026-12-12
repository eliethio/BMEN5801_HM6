import os
import zipfile
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MedicalMNISTSubset(Dataset):
    """Loads the first `max_per_class` sorted grayscale images from each class folder."""

    def __init__(self, class_dirs: dict[str, str], max_per_class: int = 200, transform=None):
        self.samples = []
        self.class_names = sorted(class_dirs.keys())
        self.transform = transform
        valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

        for label_idx, cls_name in enumerate(self.class_names):
            cls_folder = class_dirs[cls_name]
            files = sorted(
                [f for f in os.listdir(cls_folder) if f.lower().endswith(valid_exts)]
            )[:max_per_class]
            for fname in files:
                self.samples.append((os.path.join(cls_folder, fname), label_idx, fname))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label, _ = self.samples[idx]
        img = Image.open(img_path).convert('L')
        if self.transform:
            img = self.transform(img)
        return img, label


def resolve_paths():
    cwd = os.getcwd()
    base_dir = os.path.dirname(cwd) if os.path.basename(cwd) == 'src' else cwd

    data_dir = os.path.join(base_dir, 'data')
    src_dir = os.path.join(base_dir, 'src')
    figures_dir = os.path.join(base_dir, 'results', 'figures')
    tables_dir = os.path.join(base_dir, 'results', 'tables')

    for d in [src_dir, figures_dir, tables_dir]:
        os.makedirs(d, exist_ok=True)

    return base_dir, data_dir, figures_dir, tables_dir


def find_class_folders(data_dir: str) -> dict[str, str]:
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Expected directory not found: {data_dir}")

    for fname in os.listdir(data_dir):
        if fname.lower().endswith('.zip'):
            zip_path = os.path.join(data_dir, fname)
            extract_target = os.path.join(data_dir, os.path.splitext(fname)[0])
            if not os.path.exists(extract_target):
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    zf.extractall(extract_target)

    class_dirs = {}
    for root, _, files in os.walk(data_dir):
        if '__MACOSX' in root or os.path.basename(root).startswith('.'):
            continue
        img_files = [f for f in files if f.lower().endswith(valid_exts)]
        if len(img_files) > 0:
            cls_name = os.path.basename(root)
            class_dirs[cls_name] = root

    return class_dirs


class SimpleCNN(nn.Module):
    """2-layer CNN with 3x3 kernels, 16 filters per conv layer, and configurable dropout."""

    def __init__(self, num_classes: int = 6, dropout_p: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Dropout2d(p=dropout_p),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def evaluate_loader(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train_cnn_run(
    train_subset: Subset,
    val_loader: DataLoader,
    num_classes: int,
    dropout_p: float,
    lr: float,
    num_epochs: int = 100,
    batch_size: int = 32,
    seed: int = 42,
    device: torch.device = torch.device('cpu'),
):
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, generator=generator)

    model = SimpleCNN(num_classes=num_classes, dropout_p=dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, num_epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)

        history.append({
            'Epoch': epoch,
            'Train_Loss': train_loss,
            'Train_Acc': train_acc,
            'Val_Loss': val_loss,
            'Val_Acc': val_acc,
        })

    return model, pd.DataFrame(history)


def summarize_history(df: pd.DataFrame, config_label: str, dropout_p: float, lr: float, test_acc: float) -> dict:
    min_vl_row = df.loc[df['Val_Loss'].idxmin()]
    max_va_row = df.loc[df['Val_Acc'].idxmax()]
    final_row = df.iloc[-1]
    return {
        'Configuration': config_label,
        'Dropout_p': dropout_p,
        'Learning_Rate': lr,
        'Min_Val_Loss': round(float(min_vl_row['Val_Loss']), 4),
        'Min_Val_Loss_Epoch': int(min_vl_row['Epoch']),
        'Max_Val_Acc': round(float(max_va_row['Val_Acc']), 4),
        'Max_Val_Acc_Epoch': int(max_va_row['Epoch']),
        'Final_Train_Loss_Ep100': round(float(final_row['Train_Loss']), 4),
        'Final_Train_Acc_Ep100': round(float(final_row['Train_Acc']), 4),
        'Final_Val_Loss_Ep100': round(float(final_row['Val_Loss']), 4),
        'Final_Val_Acc_Ep100': round(float(final_row['Val_Acc']), 4),
        'Test_Acc_Ep100': round(float(test_acc), 4),
    }


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    class_dirs = find_class_folders(data_dir)
    dataset = MedicalMNISTSubset(class_dirs, max_per_class=200, transform=transforms.ToTensor())
    class_names = dataset.class_names

    # Identical stratified 64:16:20 train:val:test split (seed=42)
    indices = np.arange(len(dataset))
    targets = np.array([s[1] for s in dataset.samples])

    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=targets, random_state=42
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.20, stratify=targets[train_val_idx], random_state=42
    )

    train_subset = Subset(dataset, train_idx)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=32, shuffle=False)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=32, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    # Define the 5 unique configurations across 1(c)(i), 1(c)(ii), and 1(c)(iii)
    configs = [
        ('Baseline (p=0.0, lr=0.001)', 0.0, 0.001),
        ('Dropout p=0.2 (lr=0.001)', 0.2, 0.001),
        ('Dropout p=0.4 (lr=0.001)', 0.4, 0.001),
        ('LR=0.0001 (p=0.0)', 0.0, 0.0001),
        ('LR=0.01 (p=0.0)', 0.0, 0.01),
    ]

    trained_models = {}
    histories = {}
    summary_rows = []

    for label, p_drop, lr_val in configs:
        print(f"\n--- Training CNN: {label} ---")
        model, hist_df = train_cnn_run(
            train_subset=train_subset,
            val_loader=val_loader,
            num_classes=len(class_names),
            dropout_p=p_drop,
            lr=lr_val,
            num_epochs=100,
            batch_size=32,
            seed=42,
            device=device,
        )
        _, test_acc = evaluate_loader(model, test_loader, criterion, device)
        trained_models[(p_drop, lr_val)] = model
        histories[(p_drop, lr_val)] = hist_df

        summary_rows.append(summarize_history(hist_df, label, p_drop, lr_val, test_acc))
        ep10 = hist_df.iloc[9]
        ep50 = hist_df.iloc[49]
        ep100 = hist_df.iloc[99]
        print(
            f"Ep 10: TrainLoss={ep10['Train_Loss']:.4f}, ValLoss={ep10['Val_Loss']:.4f}, ValAcc={ep10['Val_Acc']:.4f} | "
            f"Ep 50: TrainLoss={ep50['Train_Loss']:.4f}, ValLoss={ep50['Val_Loss']:.4f}, ValAcc={ep50['Val_Acc']:.4f} | "
            f"Ep 100: TrainLoss={ep100['Train_Loss']:.4f}, ValLoss={ep100['Val_Loss']:.4f}, ValAcc={ep100['Val_Acc']:.4f} | "
            f"TestAcc={test_acc:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = os.path.join(tables_dir, 'problem_1c_hyperparameter_summary.csv')
    summary_df.to_csv(summary_csv_path, index=False)

    print("\n=== Problem 1(c): Summary Across Dropout & Learning Rate Sweeps ===")
    print(summary_df.to_string(index=False))

    # Save full epoch histories for all 5 runs
    all_hist_frames = []
    for (p_drop, lr_val), h_df in histories.items():
        temp = h_df.copy()
        temp['Dropout_p'] = p_drop
        temp['Learning_Rate'] = lr_val
        all_hist_frames.append(temp)
    pd.concat(all_hist_frames, ignore_index=True).to_csv(
        os.path.join(tables_dir, 'problem_1c_all_epoch_histories.csv'), index=False
    )

    # 1(c)(i): Baseline CNN (p=0.0, lr=0.001) curves & test classification report
    base_hist = histories[(0.0, 0.001)]
    base_model = trained_models[(0.0, 0.001)]

    fig_i, axes_i = plt.subplots(1, 2, figsize=(13, 4.6))
    axes_i[0].plot(base_hist['Epoch'], base_hist['Train_Loss'], label='Train Loss', linewidth=2, color='#1E3A5F')
    axes_i[0].plot(base_hist['Epoch'], base_hist['Val_Loss'], label='Validation Loss', linewidth=2, color='#D97706')
    axes_i[0].set_title('Baseline 2D CNN Loss (p=0.0, lr=0.001)', fontsize=11, fontweight='bold')
    axes_i[0].set_xlabel('Epoch')
    axes_i[0].set_ylabel('Cross-Entropy Loss')
    axes_i[0].legend()
    axes_i[0].grid(True, linestyle=':', alpha=0.6)

    axes_i[1].plot(base_hist['Epoch'], base_hist['Train_Acc'], label='Train Accuracy', linewidth=2, color='#1E3A5F')
    axes_i[1].plot(base_hist['Epoch'], base_hist['Val_Acc'], label='Validation Accuracy', linewidth=2, color='#059669')
    axes_i[1].set_title('Baseline 2D CNN Accuracy (p=0.0, lr=0.001)', fontsize=11, fontweight='bold')
    axes_i[1].set_xlabel('Epoch')
    axes_i[1].set_ylabel('Accuracy')
    axes_i[1].set_ylim([0.0, 1.05])
    axes_i[1].legend()
    axes_i[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_1c_i_baseline_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Baseline CNN Test Set Classification Report & Confusion Matrix (used here & in 1(d)(ii))
    base_model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = base_model(images.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    print("\n=== Baseline 2D CNN (p=0.0, lr=0.001) Held-Out Test Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    rep_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    pd.DataFrame(rep_dict).transpose().reset_index().rename(columns={'index': 'Class_or_Metric'}).to_csv(
        os.path.join(tables_dir, 'problem_1c_baseline_classification_report.csv'), index=False
    )

    cm_cnn = confusion_matrix(all_labels, all_preds)
    cm_cnn_df = pd.DataFrame(cm_cnn, index=[f"True_{c}" for c in class_names], columns=[f"Pred_{c}" for c in class_names])
    cm_cnn_df.to_csv(os.path.join(tables_dir, 'problem_1c_baseline_confusion_matrix.csv'))
    print("Baseline 2D CNN Test Confusion Matrix:")
    print(cm_cnn_df.to_string())

    # 1(c)(ii): Dropout sweep (0.0, 0.2, 0.4) at lr=0.001
    fig_ii, axes_ii = plt.subplots(1, 2, figsize=(13, 4.8))
    drop_styles = [
        (0.0, 'Dropout p = 0.0', '#1E3A5F'),
        (0.2, 'Dropout p = 0.2', '#059669'),
        (0.4, 'Dropout p = 0.4', '#D97706'),
    ]
    for p_val, lbl, col in drop_styles:
        h = histories[(p_val, 0.001)]
        axes_ii[0].plot(h['Epoch'], h['Train_Loss'], label=lbl, linewidth=2, color=col)
        axes_ii[1].plot(h['Epoch'], h['Val_Loss'], label=lbl, linewidth=2, color=col)

    axes_ii[0].set_title('CNN Training Loss vs. Dropout (lr = 0.001)', fontsize=11, fontweight='bold')
    axes_ii[0].set_xlabel('Epoch')
    axes_ii[0].set_ylabel('Cross-Entropy Loss')
    axes_ii[0].legend()
    axes_ii[0].grid(True, linestyle=':', alpha=0.6)

    axes_ii[1].set_title('CNN Validation Loss vs. Dropout (lr = 0.001)', fontsize=11, fontweight='bold')
    axes_ii[1].set_xlabel('Epoch')
    axes_ii[1].set_ylabel('Cross-Entropy Loss')
    axes_ii[1].legend()
    axes_ii[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_1c_ii_dropout_sweep.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # 1(c)(iii): Learning Rate sweep (0.0001, 0.001, 0.01) at dropout=0.0
    fig_iii, axes_iii = plt.subplots(1, 2, figsize=(13, 4.8))
    lr_styles = [
        (0.0001, 'LR = 0.0001', '#7C3AED'),
        (0.001, 'LR = 0.001', '#1E3A5F'),
        (0.01, 'LR = 0.01', '#DC2626'),
    ]
    for lr_val, lbl, col in lr_styles:
        h = histories[(0.0, lr_val)]
        axes_iii[0].plot(h['Epoch'], h['Train_Loss'], label=lbl, linewidth=2, color=col)
        axes_iii[1].plot(h['Epoch'], h['Val_Loss'], label=lbl, linewidth=2, color=col)

    axes_iii[0].set_title('CNN Training Loss vs. Learning Rate (Dropout = 0.0)', fontsize=11, fontweight='bold')
    axes_iii[0].set_xlabel('Epoch')
    axes_iii[0].set_ylabel('Cross-Entropy Loss')
    axes_iii[0].legend()
    axes_iii[0].grid(True, linestyle=':', alpha=0.6)

    axes_iii[1].set_title('CNN Validation Loss vs. Learning Rate (Dropout = 0.0)', fontsize=11, fontweight='bold')
    axes_iii[1].set_xlabel('Epoch')
    axes_iii[1].set_ylabel('Cross-Entropy Loss')
    axes_iii[1].legend()
    axes_iii[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_1c_iii_lr_sweep.png'), dpi=300, bbox_inches='tight')
    plt.show()

    print(f"\nSaved all Problem 1(c) tables to: {tables_dir}")
    print(f"Saved all Problem 1(c) figures to: {figures_dir}")


if __name__ == '__main__':
    main()