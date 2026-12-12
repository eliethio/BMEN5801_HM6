import os
import zipfile
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import Dataset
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
    """Extracts any zip archive under data/ if needed and locates the 6 class directories."""
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')

    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Expected directory not found: {data_dir}")

    # Extract any .zip archive found in data/ if not already extracted
    for fname in os.listdir(data_dir):
        if fname.lower().endswith('.zip'):
            zip_path = os.path.join(data_dir, fname)
            extract_target = os.path.join(data_dir, os.path.splitext(fname)[0])
            if not os.path.exists(extract_target):
                print(f"Extracting {zip_path} -> {extract_target} ...")
                with zipfile.ZipFile(zip_path, 'r') as zf:
                    zf.extractall(extract_target)

    # Walk data/ to locate directories containing image files
    class_dirs = {}
    for root, _, files in os.walk(data_dir):
        if '__MACOSX' in root or os.path.basename(root).startswith('.'):
            continue
        img_files = [f for f in files if f.lower().endswith(valid_exts)]
        if len(img_files) > 0:
            cls_name = os.path.basename(root)
            class_dirs[cls_name] = root

    return class_dirs


def main():
    set_seed(42)
    _, data_dir, figures_dir, tables_dir = resolve_paths()

    class_dirs = find_class_folders(data_dir)
    if not class_dirs:
        print(f"ERROR: No image folders found inside {data_dir}.")
        print(f"Contents of {data_dir}: {os.listdir(data_dir)}")
        return

    transform = transforms.ToTensor()
    dataset = MedicalMNISTSubset(class_dirs, max_per_class=200, transform=transform)
    class_names = dataset.class_names

    # Build and save dataset verification table
    summary_rows = []
    for idx, cls_name in enumerate(class_names):
        cls_samples = [s for s in dataset.samples if s[1] == idx]
        first_tensor, _ = dataset[idx * 200]
        summary_rows.append({
            'Class_Index': idx,
            'Class_Name': cls_name,
            'Selected_Image_Count': len(cls_samples),
            'Image_Shape_CHW': str(tuple(first_tensor.shape)),
            'First_File_Example': cls_samples[0][2],
            'Pixel_Min': round(float(first_tensor.min()), 4),
            'Pixel_Max': round(float(first_tensor.max()), 4),
        })

    summary_df = pd.DataFrame(summary_rows)
    table_path = os.path.join(tables_dir, 'problem_1a_dataset_summary.csv')
    summary_df.to_csv(table_path, index=False)

    print("=== Problem 1(a): Medical MNIST Subset Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nTotal images loaded: {len(dataset)}")
    print(f"Saved table to: {table_path}")

    # Plot one representative example from each class
    fig, axes = plt.subplots(1, len(class_names), figsize=(16, 3.2))
    for idx, cls_name in enumerate(class_names):
        _, _, fname = dataset.samples[idx * 200]
        img_data, _ = dataset[idx * 200]
        axes[idx].imshow(img_data.squeeze(0).numpy(), cmap='gray', vmin=0.0, vmax=1.0)
        axes[idx].set_title(f"{cls_name}\n({fname})", fontsize=10, fontweight='bold')
        axes[idx].axis('off')

    plt.suptitle(
        "Representative Grayscale Examples Across the Six Medical MNIST Classes",
        fontsize=12,
        fontweight='bold',
        y=1.04,
    )
    plt.tight_layout()

    fig_path = os.path.join(figures_dir, 'problem_1a_class_examples.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Saved figure to: {fig_path}")


if __name__ == '__main__':
    main()