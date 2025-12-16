#!/usr/bin/env python3
"""
AI Image Detector - Inference Script
Detects whether an image is AI-generated or real using trained models.

Usage:
    # Single image with ensemble (default - combines all 3 methods)
    python detector.py image.jpg
    
    # Process entire folder
    python3 detector.py test_images/
    
    # JSON output for automation (machine-readable)
    python3 detector.py image.jpg --format json
    
    # Use specific detector (gradient, fft, cnn, or ensemble)
    python3 detector.py image.jpg --model cnn
    
    # Custom threshold (default 0.5)
    python detector.py image.jpg --threshold 0.7

Models:
    --model ensemble: Combines gradient (20%), FFT (30%), CNN (50%) - most robust
    --model gradient: Sobel gradient statistics only
    --model fft: Frequency domain analysis only
    --model cnn: Convolutional neural network only

Output:
    --format simple: Human-readable with emojis (default)
    --format json: Machine-readable for automation/APIs
"""
import argparse
import json
import logging
import sys
from pathlib import Path
import torch
import numpy as np
from joblib import load
from tabulate import tabulate
from utils import extract_gradient_features, extract_fft_features, preprocess_image

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# Import SimpleCNN from training script
from train import SimpleCNN


def load_models(models_dir='models'):
    """
    Load all saved models and preprocessors
    
    Returns:
        dict with keys: cnn, gradient_clf, gradient_scaler, fft_clf, fft_scaler, metadata
    """
    models_dir = Path(models_dir)
    
    if not models_dir.exists():
        raise FileNotFoundError(
            f"Models directory not found: {models_dir}\n"
            f"Please run 'python train.py' first to train and save models."
        )
    
    logger.info(f"📂 Loading models from {models_dir}...")
    
    # Load PyTorch CNN
    cnn_model = SimpleCNN()
    cnn_model.load_state_dict(torch.load(models_dir / 'cnn_model.pt', 
                                         map_location='cpu'))
    cnn_model.eval()
    logger.debug(f"   ✓ Loaded CNN model")
    
    # Load sklearn models
    gradient_clf = load(models_dir / 'gradient_classifier.joblib')
    gradient_scaler = load(models_dir / 'gradient_scaler.joblib')
    logger.debug(f"   ✓ Loaded gradient detector")
    fft_clf = load(models_dir / 'fft_classifier.joblib')
    fft_scaler = load(models_dir / 'fft_scaler.joblib')
    logger.debug(f"   ✓ Loaded FFT detector")
    
    # Load metadata
    with open(models_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    logger.info(f"✅ Models loaded successfully")
    logger.info(f"   Trained on: {metadata['training_date']}")
    logger.info(f"   Dataset: {metadata['dataset']}")
    logger.info("")
    
    return {
        'cnn': cnn_model,
        'gradient_clf': gradient_clf,
        'gradient_scaler': gradient_scaler,
        'fft_clf': fft_clf,
        'fft_scaler': fft_scaler,
        'metadata': metadata
    }


def predict_image(img_path, models, method='ensemble'):
    """
    Run detection on a single image
    
    Args:
        img_path: Path to image file
        models: Dict of loaded models
        method: 'gradient', 'fft', 'cnn', or 'ensemble'
    
    Returns:
        dict with prediction probabilities
    """
    # Load and preprocess image
    img_tensor = preprocess_image(img_path, target_size=(32, 32))
    
    results = {}
    
    # Gradient detector
    if method in ['gradient', 'ensemble']:
        grad_feats = extract_gradient_features(img_tensor)
        grad_feats_scaled = models['gradient_scaler'].transform(grad_feats)
        grad_prob = models['gradient_clf'].predict_proba(grad_feats_scaled)[0, 1]
        results['gradient'] = float(grad_prob)
    
    # FFT detector
    if method in ['fft', 'ensemble']:
        fft_feats = extract_fft_features(img_tensor)
        fft_feats_scaled = models['fft_scaler'].transform(fft_feats)
        fft_prob = models['fft_clf'].predict_proba(fft_feats_scaled)[0, 1]
        results['fft'] = float(fft_prob)
    
    # CNN detector
    if method in ['cnn', 'ensemble']:
        with torch.no_grad():
            cnn_logit = models['cnn'](img_tensor)
            cnn_prob = torch.sigmoid(cnn_logit).item()
        results['cnn'] = float(cnn_prob)
    
    # Ensemble (weighted average)
    if method == 'ensemble':
        # Weights based on AUC performance (CNN gets highest weight)
        ensemble_prob = 0.2 * results['gradient'] + 0.3 * results['fft'] + 0.5 * results['cnn']
        results['ensemble'] = float(ensemble_prob)
    
    return results


def format_output(img_path, predictions, format_type='simple', threshold=0.5):
    """
    Format prediction output
    
    Args:
        img_path: Path to image
        predictions: Dict of prediction probabilities
        format_type: 'simple' or 'json'
        threshold: Classification threshold
    """
    if format_type == 'json':
        output = {
            'file': str(img_path),
            'predictions': predictions,
            'verdict': 'AI' if predictions.get('ensemble', predictions[list(predictions.keys())[0]]) > threshold else 'Real',
            'confidence': 'high' if abs(predictions.get('ensemble', predictions[list(predictions.keys())[0]]) - 0.5) > 0.3 else 'medium'
        }
        logger.info(json.dumps(output, indent=2))
    else:
        # Simple format with table
        main_prob = predictions.get('ensemble', predictions[list(predictions.keys())[0]])
        verdict = 'AI' if main_prob > threshold else 'Real'
        real_prob = (1 - main_prob) * 100
        ai_prob = main_prob * 100
        
        verdict_emoji = '🤖' if verdict == 'AI' else '📷'
        
        # Main verdict
        logger.info(f"\n{'='*70}")
        logger.info(f"📄 File: {img_path.name}")
        logger.info(f"🎯 Verdict: {verdict_emoji} {verdict} (Real: {real_prob:.1f}% | AI: {ai_prob:.1f}%)")
        
        # Show detailed breakdown if ensemble
        if len(predictions) > 1 and 'ensemble' in predictions:
            logger.info("")
            table_data = []
            
            # Order: Gradient, FFT, CNN, Ensemble
            method_order = ['gradient', 'fft', 'cnn', 'ensemble']
            method_names = {
                'gradient': 'Gradient Features',
                'fft': 'FFT Features',
                'cnn': 'CNN',
                'ensemble': 'Ensemble (Final)'
            }
            
            for method in method_order:
                if method in predictions:
                    ai_p = predictions[method] * 100
                    real_p = (1 - predictions[method]) * 100
                    verdict_m = '🤖 AI' if predictions[method] > threshold else '📷 Real'
                    
                    # Add weight info for ensemble components
                    if method == 'gradient':
                        name = f"{method_names[method]} (20% weight)"
                    elif method == 'fft':
                        name = f"{method_names[method]} (30% weight)"
                    elif method == 'cnn':
                        name = f"{method_names[method]} (50% weight)"
                    else:
                        name = method_names[method]
                    
                    table_data.append([name, f"{real_p:.1f}%", f"{ai_p:.1f}%", verdict_m])
            
            headers = ["Method", "Real", "AI", "Prediction"]
            table = tabulate(table_data, headers=headers, tablefmt="simple")
            logger.info(table)
        
        logger.info(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description='Detect AI-generated images using trained models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (ensemble of all 3 methods)
  python detector.py photo.jpg
  
  # Batch processing
  python detector.py my_images_folder/
  
  # JSON output for automation
  python detector.py photo.jpg --format json
  
  # Use specific detector
  python detector.py photo.jpg --model cnn
  python detector.py photo.jpg --model gradient
  
  # Custom threshold (higher = stricter AI detection)
  python detector.py photo.jpg --threshold 0.7

Model Options:
  ensemble  Combines all 3 methods (20% gradient + 30% FFT + 50% CNN) - most robust
  gradient  Sobel edge statistics (70-75% AUC)
  fft       Frequency domain analysis (71-83% AUC)
  cnn       Deep learning detector (85-97% AUC)

Output Formats:
  simple    Human-readable: "photo.jpg  Real: 23% | AI: 77% → 🤖 AI"
  json      Machine-readable: {"file": "photo.jpg", "predictions": {...}, "verdict": "AI"}
        """
    )
    
    parser.add_argument('input', type=str,
                       help='Image file or folder containing images')
    parser.add_argument('--model', type=str, default='ensemble',
                       choices=['gradient', 'fft', 'cnn', 'ensemble'],
                       help='Which detector to use (default: ensemble)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold (default: 0.5)')
    parser.add_argument('--format', type=str, default='simple',
                       choices=['simple', 'json'],
                       help='Output format (default: simple)')
    parser.add_argument('--models-dir', type=str, default='models',
                       help='Directory containing trained models (default: models)')
    
    args = parser.parse_args()
    
    # Load models
    try:
        models = load_models(args.models_dir)
    except FileNotFoundError as e:
        logger.error(f"❌ Error: {e}")
        sys.exit(1)
    
    # Get image paths
    input_path = Path(args.input)
    
    if input_path.is_file():
        image_paths = [input_path]
    elif input_path.is_dir():
        # Find all image files in directory
        image_exts = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}
        image_paths = [p for p in input_path.iterdir() 
                      if p.suffix.lower() in image_exts]
        if not image_paths:
            logger.error(f"❌ No image files found in {input_path}")
            sys.exit(1)
        image_paths.sort()
    else:
        logger.error(f"❌ Input path does not exist: {input_path}")
        sys.exit(1)
    
    # Process images
    if args.format == 'simple' and len(image_paths) > 1:
        logger.info(f"\n{'='*70}")
        logger.info(f"🔍 Processing {len(image_paths)} images...")
        logger.info(f"{'='*70}")
    
    for img_path in image_paths:
        try:
            predictions = predict_image(img_path, models, args.model)
            format_output(img_path, predictions, args.format, args.threshold)
        except Exception as e:
            logger.error(f"\n❌ Error processing {img_path}: {e}")
            continue
    
    if args.format == 'simple' and len(image_paths) > 1:
        logger.info(f"\n{'='*70}")
        logger.info(f"✅ Processed {len(image_paths)} images")
        logger.info(f"{'='*70}\n")


if __name__ == '__main__':
    main()
