"""
AI-Generated Image Detection: Gradient, FFT, and CNN approaches
Tests on CIFAKE dataset with robustness checks for JPEG/resize
"""
import io
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageFilter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from joblib import dump
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

# Import shared utilities
from utils import extract_gradient_features, extract_fft_features

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Auto-download CIFAKE from HuggingFace
try:
    from datasets import load_dataset

    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    logger.warning("⚠️  'datasets' not installed. Install with: pip install datasets")


class CIFAKEDataset(Dataset):
    """CIFAKE dataset: Real CIFAR-10 images vs Stable Diffusion fakes"""

    def __init__(self, split='train', limit=None, seed=42,
                 jpeg_quality=None, resize_factor=1.0):
        self.jpeg_quality = jpeg_quality
        self.resize_factor = resize_factor

        if not HF_AVAILABLE:
            raise RuntimeError("Install 'datasets': pip install datasets")

        # Set cache directory to project's dataset folder
        dataset_dir = Path(__file__).parent / "dataset"
        dataset_dir.mkdir(exist_ok=True)
        logger.info(f"💾 Dataset cache directory: {dataset_dir}")
        
        logger.info(f"📥 Loading CIFAKE {split} split from HuggingFace...")
        ds = load_dataset("dragonintelligence/CIFAKE-image-dataset",
                          split=split,
                          cache_dir=str(dataset_dir))
        logger.info(f"✓ Dataset loaded: {len(ds)} total samples")

        if limit:
            logger.info(f"🎲 Sampling {limit} images (seed={seed})...")
            random.seed(seed)
            indices = random.sample(range(len(ds)), min(limit, len(ds)))
            ds = ds.select(indices)

        self.data = []
        self.labels = []

        logger.info(f"🔄 Processing images...")
        for item in ds:
            img = item['image'].convert('RGB')
            label = 1 if item['label'] == 0 else 0  # 0=real, 1=fake (dataset has 0=FAKE, 1=REAL)
            self.data.append(img)
            self.labels.append(label)

        real_count = sum(1 for l in self.labels if l == 0)
        fake_count = sum(1 for l in self.labels if l == 1)
        logger.info(f"✅ Loaded {len(self.data)} images ({real_count} real, {fake_count} fake)")
        
        if self.jpeg_quality:
            logger.info(f"🖼️  JPEG compression will be applied: quality={self.jpeg_quality}")
        if self.resize_factor != 1.0:
            logger.info(f"📐 Resize transformation will be applied: factor={self.resize_factor}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img = self.data[idx]

        # Apply degradation if specified
        if self.jpeg_quality:
            img = self._jpeg_compress(img, self.jpeg_quality)
        if self.resize_factor != 1.0:
            img = self._resize_and_restore(img, self.resize_factor)

        # Convert to tensor [0, 1]
        img_array = np.array(img).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)

        return img_tensor, self.labels[idx]

    @staticmethod
    def _jpeg_compress(img, quality):
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        return Image.open(buf).convert('RGB')

    @staticmethod
    def _resize_and_restore(img, factor):
        w, h = img.size
        small = img.resize((int(w * factor), int(h * factor)), Image.BICUBIC)
        return small.resize((w, h), Image.BICUBIC)


class SimpleCNN(nn.Module):
    """Simple CNN for binary classification"""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def train_cnn(train_loader, val_loader, device, epochs=10):
    """Train simple CNN classifier"""
    logger.info(f"🏗️  Initializing CNN model...")
    model = SimpleCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"📊 Model parameters: {total_params:,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss()
    logger.info(f"⚙️  Optimizer: Adam (lr=1e-3), Loss: BCEWithLogitsLoss")

    best_val_acc = 0
    logger.info(f"🚀 Starting training for {epochs} epochs...")

    for epoch in range(epochs):
        model.train()
        train_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.float().to(device)

            optimizer.zero_grad()
            outputs = model(images).squeeze()
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_preds, val_labels = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images).squeeze()
                probs = torch.sigmoid(outputs)
                val_preds.extend(probs.cpu().numpy())
                val_labels.extend(labels.numpy())

        val_preds = np.array(val_preds)
        val_labels = np.array(val_labels)
        val_acc = accuracy_score(val_labels, (val_preds > 0.5).astype(int))
        val_auc = roc_auc_score(val_labels, val_preds)

        if val_acc > best_val_acc:
            best_val_acc = val_acc

        avg_loss = train_loss / len(train_loader)
        logger.info(f"📈 Epoch {epoch + 1}/{epochs} - "
                   f"Loss: {avg_loss:.4f} - "
                   f"Val Acc: {val_acc:.4f} - Val AUC: {val_auc:.4f}")

    logger.info(f"🏆 Training complete! Best validation accuracy: {best_val_acc:.4f}")
    return model


def evaluate_detector(features, labels, name="Detector"):
    """
    Evaluate classical detector with PCA visualization
    
    Returns:
        X_pca: PCA-transformed features for visualization
        mean_auc: Mean AUC from cross-validation
        mean_acc: Mean accuracy from cross-validation
        final_clf: Final classifier trained on all data
        scaler: StandardScaler fitted on all data
    """
    logger.info(f"🔬 Evaluating {name}...")
    logger.info(f"   Feature shape: {features.shape}")

    # Standardize features
    logger.debug(f"   Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)

    # PCA for visualization
    logger.debug(f"   Applying PCA for visualization...")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    explained_var = sum(pca.explained_variance_ratio_) * 100
    logger.debug(f"   PCA explained variance: {explained_var:.2f}%")

    # Train logistic regression with cross-validation
    from sklearn.model_selection import StratifiedKFold
    logger.debug(f"   Running 5-fold cross-validation...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    aucs, accs = [], []
    for train_idx, test_idx in skf.split(X_scaled, labels):
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_scaled[train_idx], labels[train_idx])
        probs = clf.predict_proba(X_scaled[test_idx])[:, 1]
        preds = (probs > 0.5).astype(int)

        aucs.append(roc_auc_score(labels[test_idx], probs))
        accs.append(accuracy_score(labels[test_idx], preds))

    logger.info(f"")
    logger.info(f"📊 {name} Results:")
    logger.info(f"   Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    logger.info(f"   AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    
    # Train final classifier on all data (for saving)
    final_clf = LogisticRegression(max_iter=1000, random_state=42)
    final_clf.fit(X_scaled, labels)
    logger.debug(f"   Trained final classifier on all data")

    return X_pca, np.mean(aucs), np.mean(accs), final_clf, scaler


def plot_pca_comparison(results, output_dir):
    """Plot PCA visualizations for all scenarios"""
    logger.info(f"📊 Generating PCA comparison plots...")
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    plot_idx = 0
    for scenario, data in results.items():
        for method, (X_pca, labels, auc) in data.items():
            if plot_idx >= len(axes):
                break
                
            ax = axes[plot_idx]
            real_mask = labels == 0
            fake_mask = labels == 1

            ax.scatter(X_pca[real_mask, 0], X_pca[real_mask, 1],
                       s=5, alpha=0.4, label='Real', c='green')
            ax.scatter(X_pca[fake_mask, 0], X_pca[fake_mask, 1],
                       s=5, alpha=0.4, label='Fake', c='red')

            ax.set_title(f"{scenario}\n{method} (AUC: {auc:.3f})")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plot_idx += 1

    # Hide unused subplots
    for idx in range(plot_idx, len(axes)):
        axes[idx].set_visible(False)

    plt.tight_layout()
    output_path = output_dir / 'pca_comparison.png'
    plt.savefig(output_path, dpi=150)
    logger.info(f"💾 Saved PCA comparison to {output_path}")


def plot_performance_degradation(metrics_data, output_dir):
    """Plot performance degradation across scenarios"""
    logger.info(f"📉 Generating performance degradation chart...")
    
    scenarios = list(metrics_data.keys())
    methods = ['Gradient', 'FFT', 'CNN']
    
    # Extract AUC scores
    gradient_aucs = [metrics_data[s]['Gradient']['auc'] for s in scenarios]
    fft_aucs = [metrics_data[s]['FFT']['auc'] for s in scenarios]
    cnn_aucs = [metrics_data[s]['CNN']['auc'] for s in scenarios]
    
    x = np.arange(len(scenarios))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width, gradient_aucs, width, label='Gradient Features', color='#3498db')
    bars2 = ax.bar(x, fft_aucs, width, label='FFT Features', color='#e74c3c')
    bars3 = ax.bar(x + width, cnn_aucs, width, label='CNN', color='#2ecc71')
    
    ax.set_xlabel('Scenario', fontsize=12, fontweight='bold')
    ax.set_ylabel('AUC Score', fontsize=12, fontweight='bold')
    ax.set_title('Performance Degradation: Clean vs Real-World Conditions', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    output_path = output_dir / 'performance_degradation.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"💾 Saved performance degradation chart to {output_path}")


def plot_sample_images_with_gradients(dataset, output_dir, num_samples=2):
    """Plot sample images with their gradient visualizations"""
    logger.info(f"🖼️  Generating sample images with gradients...")
    
    # Get samples: real and fake
    real_indices = [i for i, label in enumerate(dataset.labels) if label == 0]
    fake_indices = [i for i, label in enumerate(dataset.labels) if label == 1]
    
    selected_real = np.random.choice(real_indices, num_samples, replace=False)
    selected_fake = np.random.choice(fake_indices, num_samples, replace=False)
    
    fig, axes = plt.subplots(num_samples * 2, 4, figsize=(16, num_samples * 4))
    
    for row_idx, (img_idx, img_type) in enumerate(
        [(selected_real[0], 'Real'), (selected_fake[0], 'AI-Generated'),
         (selected_real[1], 'Real'), (selected_fake[1], 'AI-Generated')]
    ):
        img_pil = dataset.data[img_idx]
        img_tensor, _ = dataset[img_idx]
        
        # Original image
        axes[row_idx, 0].imshow(img_pil)
        axes[row_idx, 0].set_title(f'{img_type} Image', fontweight='bold')
        axes[row_idx, 0].axis('off')
        
        # Compute gradients
        img_batch = img_tensor.unsqueeze(0)
        grad_features = extract_gradient_features(img_batch)
        
        # Convert to grayscale for gradient visualization
        r, g, b = img_tensor[0], img_tensor[1], img_tensor[2]
        gray = 0.2126 * r + 0.7152 * g + 0.0722 * b
        
        # Sobel gradients
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32) / 8.0
        
        gx = torch.nn.functional.conv2d(gray.unsqueeze(0).unsqueeze(0), 
                                        sobel_x.view(1, 1, 3, 3), padding=1)
        gy = torch.nn.functional.conv2d(gray.unsqueeze(0).unsqueeze(0), 
                                        sobel_y.view(1, 1, 3, 3), padding=1)
        
        mag = torch.sqrt(gx**2 + gy**2).squeeze().numpy()
        
        # Gradient magnitude
        axes[row_idx, 1].imshow(mag, cmap='hot')
        axes[row_idx, 1].set_title('Gradient Magnitude', fontweight='bold')
        axes[row_idx, 1].axis('off')
        
        # Gradient X
        axes[row_idx, 2].imshow(gx.squeeze().numpy(), cmap='seismic', vmin=-0.5, vmax=0.5)
        axes[row_idx, 2].set_title('Gradient X', fontweight='bold')
        axes[row_idx, 2].axis('off')
        
        # Gradient Y
        axes[row_idx, 3].imshow(gy.squeeze().numpy(), cmap='seismic', vmin=-0.5, vmax=0.5)
        axes[row_idx, 3].set_title('Gradient Y', fontweight='bold')
        axes[row_idx, 3].axis('off')
    
    plt.tight_layout()
    output_path = output_dir / 'sample_images_gradients.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"💾 Saved sample images with gradients to {output_path}")


def plot_fft_spectra(dataset, output_dir, num_samples=1):
    """Plot FFT magnitude spectra for real vs AI images"""
    logger.info(f"📊 Generating FFT spectra comparison...")
    
    # Get one real and one fake image
    real_idx = [i for i, label in enumerate(dataset.labels) if label == 0][0]
    fake_idx = [i for i, label in enumerate(dataset.labels) if label == 1][0]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for row_idx, (img_idx, img_type) in enumerate([(real_idx, 'Real'), (fake_idx, 'AI-Generated')]):
        img_tensor, _ = dataset[img_idx]
        
        # Convert to grayscale
        r, g, b = img_tensor[0], img_tensor[1], img_tensor[2]
        gray = (0.2126 * r + 0.7152 * g + 0.0722 * b).numpy()
        
        # Compute FFT
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        magnitude_db = 20 * np.log10(magnitude + 1e-10)
        
        # Original image
        axes[row_idx, 0].imshow(img_tensor.permute(1, 2, 0))
        axes[row_idx, 0].set_title(f'{img_type} Image', fontweight='bold')
        axes[row_idx, 0].axis('off')
        
        # FFT magnitude (log scale)
        im = axes[row_idx, 1].imshow(magnitude_db, cmap='viridis', vmin=0, vmax=100)
        axes[row_idx, 1].set_title(f'{img_type} - FFT Magnitude (dB)', fontweight='bold')
        axes[row_idx, 1].axis('off')
        plt.colorbar(im, ax=axes[row_idx, 1], fraction=0.046)
        
        # Zoomed center (DC and low frequencies)
        H, W = magnitude_db.shape
        center_crop = magnitude_db[H//2-32:H//2+32, W//2-32:W//2+32]
        im2 = axes[row_idx, 2].imshow(center_crop, cmap='viridis', vmin=0, vmax=100)
        axes[row_idx, 2].set_title(f'{img_type} - Center (Low Freq)', fontweight='bold')
        axes[row_idx, 2].axis('off')
        plt.colorbar(im2, ax=axes[row_idx, 2], fraction=0.046)
    
    plt.tight_layout()
    output_path = output_dir / 'fft_spectra_comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"💾 Saved FFT spectra comparison to {output_path}")


def plot_radial_frequency_profile(dataset, output_dir, num_samples=50):
    """Plot average radial frequency profile for real vs AI images"""
    logger.info(f"📈 Generating radial frequency profile...")
    
    real_indices = [i for i, label in enumerate(dataset.labels) if label == 0][:num_samples]
    fake_indices = [i for i, label in enumerate(dataset.labels) if label == 1][:num_samples]
    
    def compute_radial_profile(img_tensor):
        r, g, b = img_tensor[0], img_tensor[1], img_tensor[2]
        gray = (0.2126 * r + 0.7152 * g + 0.0722 * b).numpy()
        
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        H, W = gray.shape
        center_h, center_w = H // 2, W // 2
        y, x = np.ogrid[:H, :W]
        radius = np.sqrt((x - center_w)**2 + (y - center_h)**2)
        
        max_radius = min(H, W) // 2
        n_bins = 16
        radial_profile = []
        
        for r_idx in range(n_bins):
            r_min = (r_idx / n_bins) * max_radius
            r_max = ((r_idx + 1) / n_bins) * max_radius
            mask = (radius >= r_min) & (radius < r_max)
            energy = np.mean(magnitude[mask]) if mask.any() else 0
            radial_profile.append(energy)
        
        return radial_profile
    
    real_profiles = []
    fake_profiles = []
    
    for idx in real_indices:
        img_tensor, _ = dataset[idx]
        real_profiles.append(compute_radial_profile(img_tensor))
    
    for idx in fake_indices:
        img_tensor, _ = dataset[idx]
        fake_profiles.append(compute_radial_profile(img_tensor))
    
    real_mean = np.mean(real_profiles, axis=0)
    real_std = np.std(real_profiles, axis=0)
    fake_mean = np.mean(fake_profiles, axis=0)
    fake_std = np.std(fake_profiles, axis=0)
    
    x = np.arange(len(real_mean))
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    ax.plot(x, real_mean, 'g-', linewidth=2, label='Real Images', marker='o')
    ax.fill_between(x, real_mean - real_std, real_mean + real_std, alpha=0.3, color='green')
    
    ax.plot(x, fake_mean, 'r-', linewidth=2, label='AI-Generated Images', marker='s')
    ax.fill_between(x, fake_mean - fake_std, fake_mean + fake_std, alpha=0.3, color='red')
    
    ax.set_xlabel('Frequency Band (0=DC, 15=High Freq)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Average Magnitude', fontsize=12, fontweight='bold')
    ax.set_title('Radial Frequency Profile: Real vs AI-Generated Images', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    output_path = output_dir / 'radial_frequency_profile.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    logger.info(f"💾 Saved radial frequency profile to {output_path}")


def save_models(models_dir, gradient_clf, gradient_scaler, fft_clf, fft_scaler, 
                cnn_model, metrics_data):
    """
    Save all trained models and preprocessors
    
    Args:
        models_dir: Directory to save models
        gradient_clf: LogisticRegression for gradient features
        gradient_scaler: StandardScaler for gradient features
        fft_clf: LogisticRegression for FFT features
        fft_scaler: StandardScaler for FFT features
        cnn_model: SimpleCNN model
        metrics_data: Dict with performance metrics
    """
    models_dir = Path(models_dir)
    models_dir.mkdir(exist_ok=True)
    
    logger.info("")
    logger.info("="*70)
    logger.info("💾 Saving trained models...")
    logger.info("="*70)
    
    # Save PyTorch CNN model (.pt)
    cnn_path = models_dir / 'cnn_model.pt'
    torch.save(cnn_model.state_dict(), cnn_path)
    logger.info(f"✓ Saved CNN model: {cnn_path}")
    
    # Save sklearn models (.joblib with compression)
    gradient_clf_path = models_dir / 'gradient_classifier.joblib'
    gradient_scaler_path = models_dir / 'gradient_scaler.joblib'
    fft_clf_path = models_dir / 'fft_classifier.joblib'
    fft_scaler_path = models_dir / 'fft_scaler.joblib'
    
    dump(gradient_clf, gradient_clf_path, compress=3)
    dump(gradient_scaler, gradient_scaler_path, compress=3)
    dump(fft_clf, fft_clf_path, compress=3)
    dump(fft_scaler, fft_scaler_path, compress=3)
    
    logger.info(f"✓ Saved Gradient classifier: {gradient_clf_path}")
    logger.info(f"✓ Saved Gradient scaler: {gradient_scaler_path}")
    logger.info(f"✓ Saved FFT classifier: {fft_clf_path}")
    logger.info(f"✓ Saved FFT scaler: {fft_scaler_path}")
    
    # Save metadata (.json)
    metadata = {
        'training_date': datetime.now().isoformat(),
        'dataset': 'CIFAKE (CIFAR-10 vs Stable Diffusion v1.4)',
        'training_samples': 5000,
        'validation_samples': 2000,
        'metrics': metrics_data,
        'python_version': sys.version,
        'torch_version': torch.__version__,
    }
    
    metadata_path = models_dir / 'metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"✓ Saved metadata: {metadata_path}")
    logger.info("")
    logger.info(f"📦 All models saved to: {models_dir.absolute()}")
    logger.info("="*70)


def main():
    logger.info("="*70)
    logger.info("🚀 AI-Generated Image Detection Experiment")
    logger.info("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"🔧 Using device: {device}")
    if torch.cuda.is_available():
        logger.info(f"   GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"   CUDA version: {torch.version.cuda}")
    
    output_dir = Path('detection_results')
    output_dir.mkdir(exist_ok=True)
    logger.info(f"📁 Output directory: {output_dir.absolute()}")

    # Test scenarios
    scenarios = {
        'Raw Images': {'jpeg_quality': None, 'resize_factor': 1.0},
        'JPEG Q=75': {'jpeg_quality': 75, 'resize_factor': 1.0},
        'Resized (0.5x)': {'jpeg_quality': None, 'resize_factor': 0.5},
    }

    results = {}
    metrics_data = {}  # Store metrics for performance degradation chart

    for scenario_idx, (scenario_name, params) in enumerate(scenarios.items(), 1):
        logger.info("")
        logger.info("="*70)
        logger.info(f"🧪 Scenario {scenario_idx}/{len(scenarios)}: {scenario_name}")
        logger.info(f"   Parameters: {params}")
        logger.info("="*70)

        # Load dataset
        logger.info(f"📦 Loading datasets...")
        train_ds = CIFAKEDataset('train', limit=5000, **params)
        val_ds = CIFAKEDataset('test', limit=2000, **params)

        batch_size = 64
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        logger.info(f"✓ DataLoaders created (batch_size={batch_size})")
        logger.info(f"   Training batches: {len(train_loader)}")
        logger.info(f"   Validation batches: {len(val_loader)}")

        # Collect features
        logger.info("")
        logger.info(f"🔍 Extracting features from validation set...")
        gradient_feats, fft_feats, all_labels = [], [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)

                grad_f = extract_gradient_features(images)
                fft_f = extract_fft_features(images)

                gradient_feats.append(grad_f)
                fft_feats.append(fft_f)
                all_labels.extend(labels.numpy())

        gradient_feats = np.vstack(gradient_feats)
        fft_feats = np.vstack(fft_feats)
        all_labels = np.array(all_labels)
        logger.info(f"✓ Feature extraction complete")
        logger.info(f"   Gradient features: {gradient_feats.shape}")
        logger.info(f"   FFT features: {fft_feats.shape}")

        # Evaluate detectors
        grad_pca, grad_auc, grad_acc, grad_clf, grad_scaler = evaluate_detector(
            gradient_feats, all_labels, "Gradient Features")

        fft_pca, fft_auc, fft_acc, fft_clf, fft_scaler = evaluate_detector(
            fft_feats, all_labels, "FFT Features")

        # Train CNN
        logger.info("")
        logger.info(f"🧠 Training CNN classifier...")
        cnn_model = train_cnn(train_loader, val_loader, device, epochs=5)

        # Evaluate CNN
        logger.info(f"🔍 Evaluating CNN on validation set...")
        cnn_model.eval()
        cnn_preds, cnn_labels = [], []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = cnn_model(images).squeeze()
                probs = torch.sigmoid(outputs)
                cnn_preds.extend(probs.cpu().numpy())
                cnn_labels.extend(labels.numpy())

        cnn_auc = roc_auc_score(cnn_labels, cnn_preds)
        cnn_acc = accuracy_score(cnn_labels, (np.array(cnn_preds) > 0.5).astype(int))

        logger.info(f"")
        logger.info(f"📊 CNN Detector Results:")
        logger.info(f"   Accuracy: {cnn_acc:.4f}")
        logger.info(f"   AUC: {cnn_auc:.4f}")

        results[scenario_name] = {
            'Gradient': (grad_pca, all_labels, grad_auc),
            'FFT': (fft_pca, all_labels, fft_auc),
        }
        
        # Store metrics for performance degradation chart
        metrics_data[scenario_name] = {
            'Gradient': {'auc': grad_auc, 'acc': grad_acc},
            'FFT': {'auc': fft_auc, 'acc': fft_acc},
            'CNN': {'auc': cnn_auc, 'acc': cnn_acc}
        }
        
        # Generate additional visualizations (only for first scenario to avoid redundancy)
        if scenario_idx == 1:
            logger.info("")
            logger.info(f"📊 Generating additional visualizations...")
            plot_sample_images_with_gradients(val_ds, output_dir, num_samples=2)
            plot_fft_spectra(val_ds, output_dir)
            plot_radial_frequency_profile(val_ds, output_dir, num_samples=50)
            
            # Save models from first scenario (Raw Images - best baseline)
            models_dir = Path('models')
            save_models(models_dir, grad_clf, grad_scaler, fft_clf, fft_scaler,
                       cnn_model, metrics_data)

    # Generate final plots
    logger.info("")
    logger.info("="*70)
    logger.info("📊 Generating summary visualizations...")
    plot_pca_comparison(results, output_dir)
    plot_performance_degradation(metrics_data, output_dir)

    logger.info("")
    logger.info("="*70)
    logger.info("✅ Experiment complete!")
    logger.info("="*70)


if __name__ == '__main__':
    main()