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


def build_mlp_model(input_dim: int = 64 * 64, hidden_dim: int = 128, num_classes: int = 6) -> nn.Module:
    """Builds a single-hidden-layer MLP using PyTorch Sequential API."""
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, num_classes),
    )
    return model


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


def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    _, data_dir, figures_dir, tables_dir = resolve_paths()
    class_dirs = find_class_folders(data_dir)
    dataset = MedicalMNISTSubset(class_dirs, max_per_class=200, transform=transforms.ToTensor())
    class_names = dataset.class_names

    # Stratified 64:16:20 train:val:test split
    indices = np.arange(len(dataset))
    targets = np.array([s[1] for s in dataset.samples])

    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.20, stratify=targets, random_state=42
    )
    # 0.16 / 0.80 = 0.20 of the remaining 80% -> 64% train, 16% val, 20% test
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.20, stratify=targets[train_val_idx], random_state=42
    )

    print(f"Split sizes -> Train: {len(train_idx)} (64%), Val: {len(val_idx)} (16%), Test: {len(test_idx)} (20%)")

    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=32, shuffle=True, generator=generator)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=32, shuffle=False)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=32, shuffle=False)

    # Model, Loss, Optimizer
    set_seed(42)
    model = build_mlp_model(input_dim=64 * 64, hidden_dim=128, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 100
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

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:3d}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

    hist_df = pd.DataFrame(history)
    hist_path = os.path.join(tables_dir, 'problem_1b_epoch_history.csv')
    hist_df.to_csv(hist_path, index=False)

    best_val_loss_row = hist_df.loc[hist_df['Val_Loss'].idxmin()]
    best_val_acc_row = hist_df.loc[hist_df['Val_Acc'].idxmax()]
    final_row = hist_df.iloc[-1]

    print("\n=== Problem 1(b)(ii): Training & Overfitting Diagnostics ===")
    print(f"Minimum Val Loss: {best_val_loss_row['Val_Loss']:.4f} at Epoch {int(best_val_loss_row['Epoch'])} "
          f"(Train Loss: {best_val_loss_row['Train_Loss']:.4f}, Val Acc: {best_val_loss_row['Val_Acc']:.4f})")
    print(f"Maximum Val Acc:  {best_val_acc_row['Val_Acc']:.4f} at Epoch {int(best_val_acc_row['Epoch'])} "
          f"(Val Loss: {best_val_acc_row['Val_Loss']:.4f})")
    print(f"Final Epoch 100:  Train Loss: {final_row['Train_Loss']:.4f}, Train Acc: {final_row['Train_Acc']:.4f} | "
          f"Val Loss: {final_row['Val_Loss']:.4f}, Val Acc: {final_row['Val_Acc']:.4f}")

    # Plot 1(b)(ii): Mean Training & Validation Loss and Accuracy across 100 epochs
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    axes[0].plot(hist_df['Epoch'], hist_df['Train_Loss'], label='Train Loss', linewidth=2, color='#1E3A5F')
    axes[0].plot(hist_df['Epoch'], hist_df['Val_Loss'], label='Validation Loss', linewidth=2, color='#D97706')
    axes[0].axvline(
        best_val_loss_row['Epoch'], color='#DC2626', linestyle='--', linewidth=1.2,
        label=f"Min Val Loss (Epoch {int(best_val_loss_row['Epoch'])})"
    )
    axes[0].set_title('MLP Mean Loss Across 100 Epochs', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=10)
    axes[0].set_ylabel('Cross-Entropy Loss', fontsize=10)
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(hist_df['Epoch'], hist_df['Train_Acc'], label='Train Accuracy', linewidth=2, color='#1E3A5F')
    axes[1].plot(hist_df['Epoch'], hist_df['Val_Acc'], label='Validation Accuracy', linewidth=2, color='#059669')
    axes[1].axvline(
        best_val_loss_row['Epoch'], color='#DC2626', linestyle='--', linewidth=1.2,
        label=f"Min Val Loss (Epoch {int(best_val_loss_row['Epoch'])})"
    )
    axes[1].set_title('MLP Mean Accuracy Across 100 Epochs', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=10)
    axes[1].set_ylabel('Accuracy', fontsize=10)
    axes[1].set_ylim([0.0, 1.05])
    axes[1].legend()
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    curves_path = os.path.join(figures_dir, 'problem_1b_training_curves.png')
    plt.savefig(curves_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Part 1(b)(iii): Evaluate on Test Set
    model.eval()
    all_preds = []
    all_labels = []
    misclassified = []

    with torch.no_grad():
        for batch_i, (images, labels) in enumerate(test_loader):
            images_dev = images.to(device)
            outputs = model(images_dev)
            preds = outputs.argmax(dim=1).cpu()

            all_preds.extend(preds.numpy())
            all_labels.extend(labels.numpy())

            for img_tensor, true_lbl, pred_lbl in zip(images, labels, preds):
                if true_lbl.item() != pred_lbl.item():
                    misclassified.append((img_tensor.squeeze(0).numpy(), true_lbl.item(), pred_lbl.item()))

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc = (all_preds == all_labels).mean()

    print("\n=== Problem 1(b)(iii): Test Set Evaluation ===")
    print(f"Test Accuracy: {test_acc:.4f} ({(all_preds == all_labels).sum()}/{len(all_labels)} correct)")
    print(f"Total Misclassified Test Images: {len(misclassified)}\n")

    report_str = classification_report(all_labels, all_preds, target_names=class_names, digits=4)
    print("Classification Report (Test Set):")
    print(report_str)

    report_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose().reset_index().rename(columns={'index': 'Class_or_Metric'})
    report_csv_path = os.path.join(tables_dir, 'problem_1b_classification_report.csv')
    report_df.to_csv(report_csv_path, index=False)

    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=[f"True_{c}" for c in class_names], columns=[f"Pred_{c}" for c in class_names])
    cm_csv_path = os.path.join(tables_dir, 'problem_1b_confusion_matrix.csv')
    cm_df.to_csv(cm_csv_path)
    print("Confusion Matrix (Test Set):")
    print(cm_df.to_string())

    # Plot Confusion Matrix
    fig_cm, ax_cm = plt.subplots(figsize=(7.2, 6.0))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax_cm, cmap='Blues', values_format='d', colorbar=True)
    ax_cm.set_title('MLP Test Set Confusion Matrix (N = 240)', fontsize=12, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    cm_fig_path = os.path.join(figures_dir, 'problem_1b_confusion_matrix.png')
    plt.savefig(cm_fig_path, dpi=300, bbox_inches='tight')
    plt.show()

    # Plot up to 6 misclassified test images
    num_show = min(6, len(misclassified))
    if num_show > 0:
        fig_mis, axes_mis = plt.subplots(1, num_show, figsize=(2.7 * num_show, 3.4))
        if num_show == 1:
            axes_mis = [axes_mis]
        for idx in range(num_show):
            img_arr, true_idx, pred_idx = misclassified[idx]
            axes_mis[idx].imshow(img_arr, cmap='gray', vmin=0.0, vmax=1.0)
            axes_mis[idx].set_title(
                f"Pred: {class_names[pred_idx]}\nActual: {class_names[true_idx]}",
                fontsize=9.5,
                fontweight='bold',
                color='#B91C1C',
            )
            axes_mis[idx].axis('off')
        plt.suptitle(
            f"Misclassified Test Examples (Showing {num_show} of {len(misclassified)})",
            fontsize=11.5,
            fontweight='bold',
            y=1.04,
        )
        plt.tight_layout()
        mis_fig_path = os.path.join(figures_dir, 'problem_1b_misclassified.png')
        plt.savefig(mis_fig_path, dpi=300, bbox_inches='tight')
        plt.show()

    print(f"\nSaved tables to: {tables_dir}")
    print(f"Saved figures to: {figures_dir}")


if __name__ == '__main__':
    main()