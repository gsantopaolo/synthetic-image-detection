"""
Shared utility functions for AI image detection
Used by both training (train.py) and inference (detector.py)
"""
import io
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def extract_gradient_features(images: torch.Tensor) -> np.ndarray:
    """
    Extract gradient-based features from images
    
    Args:
        images: (B, 3, H, W) tensor in [0, 1] range
    
    Returns:
        (B, 14) numpy array of gradient features
    """
    B, _, H, W = images.shape
    
    # Convert to grayscale (luminance)
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b  # (B, 1, H, W)
    
    # Sobel filters
    sobel_x = torch.tensor([[-1, 0, 1], 
                            [-2, 0, 2], 
                            [-1, 0, 1]], dtype=torch.float32) / 8.0
    sobel_y = torch.tensor([[-1, -2, -1], 
                            [ 0,  0,  0], 
                            [ 1,  2,  1]], dtype=torch.float32) / 8.0
    
    sobel_x = sobel_x.view(1, 1, 3, 3).to(images.device)
    sobel_y = sobel_y.view(1, 1, 3, 3).to(images.device)
    
    gx = F.conv2d(luma, sobel_x, padding=1)
    gy = F.conv2d(luma, sobel_y, padding=1)
    
    # Flatten gradients
    gx_flat = gx.view(B, -1)
    gy_flat = gy.view(B, -1)
    
    # Compute statistics
    mag = torch.sqrt(gx**2 + gy**2)
    mean_mag = mag.mean(dim=(1, 2, 3))
    
    # Covariance features
    gx_c = gx_flat - gx_flat.mean(dim=1, keepdim=True)
    gy_c = gy_flat - gy_flat.mean(dim=1, keepdim=True)
    
    cov_xx = (gx_c * gx_c).mean(dim=1)
    cov_yy = (gy_c * gy_c).mean(dim=1)
    cov_xy = (gx_c * gy_c).mean(dim=1)
    
    # Eigenvalue-based features
    trace = cov_xx + cov_yy
    det = cov_xx * cov_yy - cov_xy**2
    det = torch.clamp(det, min=0.0)
    
    # Gradient magnitude histogram (8 bins)
    mag_hist = []
    for i in range(B):
        hist = torch.histc(mag[i], bins=8, min=0, max=1)
        mag_hist.append(hist)
    mag_hist = torch.stack(mag_hist)
    
    features = torch.cat([
        mean_mag.unsqueeze(1),
        cov_xx.unsqueeze(1),
        cov_yy.unsqueeze(1),
        cov_xy.unsqueeze(1),
        trace.unsqueeze(1),
        det.unsqueeze(1),
        mag_hist
    ], dim=1)
    
    return features.detach().cpu().numpy()


def extract_fft_features(images: torch.Tensor) -> np.ndarray:
    """
    Extract frequency-domain features using FFT
    
    Args:
        images: (B, 3, H, W) tensor in [0, 1] range
    
    Returns:
        (B, 9) numpy array of FFT features
    """
    B, _, H, W = images.shape
    
    # Convert to grayscale
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    gray = 0.2126 * r + 0.7152 * g + 0.0722 * b
    
    features = []
    for i in range(B):
        img_np = gray[i, 0].cpu().numpy()
        
        # 2D FFT
        f = np.fft.fft2(img_np)
        fshift = np.fft.fftshift(f)
        magnitude = np.abs(fshift)
        
        # Log magnitude spectrum
        magnitude_db = 20 * np.log10(magnitude + 1e-10)
        
        # Radial frequency bins
        center_h, center_w = H // 2, W // 2
        y, x = np.ogrid[:H, :W]
        radius = np.sqrt((x - center_w)**2 + (y - center_h)**2)
        
        # Compute energy in frequency bands
        max_radius = min(H, W) // 2
        n_bins = 8
        radial_profile = []
        
        for r_idx in range(n_bins):
            r_min = (r_idx / n_bins) * max_radius
            r_max = ((r_idx + 1) / n_bins) * max_radius
            mask = (radius >= r_min) & (radius < r_max)
            energy = np.mean(magnitude[mask]) if mask.any() else 0
            radial_profile.append(energy)
        
        # High-frequency ratio
        high_freq_mask = radius > max_radius * 0.7
        low_freq_mask = radius < max_radius * 0.3
        high_energy = np.mean(magnitude[high_freq_mask])
        low_energy = np.mean(magnitude[low_freq_mask])
        hf_ratio = high_energy / (low_energy + 1e-10)
        
        feat = radial_profile + [hf_ratio]
        features.append(feat)
    
    return np.array(features)


def preprocess_image(img_path: str, target_size: tuple = (32, 32)) -> torch.Tensor:
    """
    Load and preprocess a single image for inference
    
    Args:
        img_path: Path to image file
        target_size: Target size (H, W), default (32, 32) for CIFAKE
    
    Returns:
        (1, 3, H, W) tensor in [0, 1] range
    """
    img = Image.open(img_path).convert('RGB')
    img = img.resize(target_size, Image.BICUBIC)
    img_array = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)
    return img_tensor


def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Apply JPEG compression to PIL Image"""
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=quality)
    buf.seek(0)
    return Image.open(buf).convert('RGB')


def resize_and_restore(img: Image.Image, factor: float) -> Image.Image:
    """Downscale then upscale image (simulates social media processing)"""
    w, h = img.size
    small = img.resize((int(w * factor), int(h * factor)), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)
