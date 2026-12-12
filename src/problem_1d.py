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
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights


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

    # Duplicate 1-channel grayscale tensor into 3 RGB channels and normalize with ImageNet stats
    resnet_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    dataset = MedicalMNISTSubset(class_dirs, max_per_class=200, transform=resnet_transform)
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

    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=32, shuffle=True, generator=generator)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=32, shuffle=False)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=32, shuffle=False)

    # Load pretrained ResNet-18 and replace classification head
    set_seed(42)
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, len(class_names))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    # =========================================================================
    # STAGE 1: Freeze all pretrained feature-extraction layers, train only head
    # =========================================================================
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    stage1_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Stage 1 (Frozen Backbone): Trainable params = {stage1_trainable:,} / {total_params:,}")

    stage1_epochs = 50
    stage1_lr = 0.001
    optimizer_s1 = optim.Adam(model.fc.parameters(), lr=stage1_lr)
    history = []

    for epoch in range(1, stage1_epochs + 1):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer_s1.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_s1.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(dim=1) == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)

        history.append({
            'Global_Epoch': epoch,
            'Stage': 'Stage 1 (Head Only)',
            'Train_Loss': train_loss,
            'Train_Acc': train_acc,
            'Val_Loss': val_loss,
            'Val_Acc': val_acc,
        })

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"[Stage 1] Epoch {epoch:2d}/{stage1_epochs} | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

    _, s1_test_acc = evaluate_loader(model, test_loader, criterion, device)
    print(f"Stage 1 Held-Out Test Accuracy (before unfreezing layer4): {s1_test_acc:.4f}")

    # =========================================================================
    # STAGE 2: Unfreeze final feature-extraction block (layer4) + fc, fine-tune
    # =========================================================================
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True

    stage2_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nStage 2 (Unfrozen layer4 + fc): Trainable params = {stage2_trainable:,} / {total_params:,}")

    stage2_epochs = 50
    stage2_lr = 0.0001  # Smaller learning rate for fine-tuning pretrained block
    optimizer_s2 = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=stage2_lr,
    )

    for s2_ep in range(1, stage2_epochs + 1):
        global_ep = stage1_epochs + s2_ep
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer_s2.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer_s2.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(dim=1) == labels).sum().item()
            running_total += labels.size(0)

        train_loss = running_loss / running_total
        train_acc = running_correct / running_total
        val_loss, val_acc = evaluate_loader(model, val_loader, criterion, device)

        history.append({
            'Global_Epoch': global_ep,
            'Stage': 'Stage 2 (Fine-Tune layer4 + fc)',
            'Train_Loss': train_loss,
            'Train_Acc': train_acc,
            'Val_Loss': val_loss,
            'Val_Acc': val_acc,
        })

        if s2_ep == 1 or s2_ep % 10 == 0:
            print(
                f"[Stage 2] Epoch {global_ep:3d}/100 | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
            )

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(tables_dir, 'problem_1d_epoch_history.csv'), index=False)

    # Plot Two-Stage Training & Validation Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(hist_df['Global_Epoch'], hist_df['Train_Loss'], label='Train Loss', linewidth=2, color='#1E3A5F')
    axes[0].plot(hist_df['Global_Epoch'], hist_df['Val_Loss'], label='Validation Loss', linewidth=2, color='#D97706')
    axes[0].axvline(stage1_epochs, color='#DC2626', linestyle='--', linewidth=1.3, label='Unfreeze layer4 (Ep 50)')
    axes[0].set_title('ResNet-18 Two-Stage Transfer Learning Loss', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Cross-Entropy Loss')
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)

    axes[1].plot(hist_df['Global_Epoch'], hist_df['Train_Acc'], label='Train Accuracy', linewidth=2, color='#1E3A5F')
    axes[1].plot(hist_df['Global_Epoch'], hist_df['Val_Acc'], label='Validation Accuracy', linewidth=2, color='#059669')
    axes[1].axvline(stage1_epochs, color='#DC2626', linestyle='--', linewidth=1.3, label='Unfreeze layer4 (Ep 50)')
    axes[1].set_title('ResNet-18 Two-Stage Transfer Learning Accuracy', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_ylim([0.0, 1.05])
    axes[1].legend()
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_1d_training_curves.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Held-Out Test Set Evaluation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    test_acc = (all_preds == all_labels).mean()

    print("\n=== Problem 1(d): Fine-Tuned ResNet-18 Held-Out Test Evaluation ===")
    print(f"Final Test Accuracy: {test_acc:.4f} ({(all_preds == all_labels).sum()}/{len(all_labels)} correct)")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

    rep_dict = classification_report(all_labels, all_preds, target_names=class_names, output_dict=True)
    resnet_rep_df = pd.DataFrame(rep_dict).transpose().reset_index().rename(columns={'index': 'Class_or_Metric'})
    resnet_rep_df.to_csv(os.path.join(tables_dir, 'problem_1d_classification_report.csv'), index=False)

    cm_res = confusion_matrix(all_labels, all_preds)
    cm_res_df = pd.DataFrame(cm_res, index=[f"True_{c}" for c in class_names], columns=[f"Pred_{c}" for c in class_names])
    cm_res_df.to_csv(os.path.join(tables_dir, 'problem_1d_confusion_matrix.csv'))
    print("ResNet-18 Test Confusion Matrix:")
    print(cm_res_df.to_string())

    fig_cm, ax_cm = plt.subplots(figsize=(7.2, 6.0))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm_res, display_labels=class_names)
    disp.plot(ax=ax_cm, cmap='Blues', values_format='d', colorbar=True)
    ax_cm.set_title('Fine-Tuned ResNet-18 Test Confusion Matrix (N = 240)', fontsize=12, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, 'problem_1d_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # Side-by-side comparison with Baseline 2D CNN from Problem 1(c)
    cnn_rep_path = os.path.join(tables_dir, 'problem_1c_baseline_classification_report.csv')
    if os.path.exists(cnn_rep_path):
        cnn_rep_df = pd.read_csv(cnn_rep_path)
        comp_df = pd.DataFrame({
            'Class_or_Metric': resnet_rep_df['Class_or_Metric'],
            'CNN_Precision': cnn_rep_df['precision'].round(4),
            'ResNet18_Precision': resnet_rep_df['precision'].round(4),
            'CNN_Recall': cnn_rep_df['recall'].round(4),
            'ResNet18_Recall': resnet_rep_df['recall'].round(4),
            'CNN_F1': cnn_rep_df['f1-score'].round(4),
            'ResNet18_F1': resnet_rep_df['f1-score'].round(4),
            'Support': resnet_rep_df['support'],
        })
        comp_csv_path = os.path.join(tables_dir, 'problem_1d_vs_1c_comparison.csv')
        comp_df.to_csv(comp_csv_path, index=False)
        print("\n=== Problem 1(d)(ii): Side-by-Side Comparison (2D CNN vs. ResNet-18) ===")
        print(comp_df.to_string(index=False))

    print(f"\nSaved all Problem 1(d) tables to: {tables_dir}")
    print(f"Saved all Problem 1(d) figures to: {figures_dir}")


if __name__ == '__main__':
    main()