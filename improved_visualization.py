import torch
import matplotlib.pyplot as plt
import numpy as np
from geometry_aware_avoidance import GeometryAwareDigitAvoidance, load_avoidance_system
from model import MNISTDiffusion
import os

def load_diffusion_model_only(model_path="results/steps_00046900.pt", device="cpu"):
    """Load just the diffusion model for normal sampling"""
    model = MNISTDiffusion(image_size=28, in_channels=1, timesteps=1000, base_dim=64, dim_mults=[2, 4])
    checkpoint = torch.load(model_path, map_location=device)
    
    # Handle EMA model loading
    if 'model_ema' in checkpoint:
        ema_state_dict = {}
        for key, value in checkpoint['model_ema'].items():
            if key == 'n_averaged':
                continue
            elif key.startswith('module.'):
                new_key = key[7:]  # Remove 'module.' prefix
                ema_state_dict[new_key] = value
            else:
                ema_state_dict[key] = value
        model.load_state_dict(ema_state_dict)
    elif 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
        
    model = model.to(device)
    model.eval()
    return model

def generate_normal_samples(diffusion_model, n_samples=20, device="cpu"):
    """Generate normal samples without digit avoidance"""
    print(f"Generating {n_samples} normal samples...")
    with torch.no_grad():
        samples = diffusion_model.sampling(n_samples, device=device)
    return samples

def generate_gentle_avoidance_samples(avoidance_system, n_samples=20, target_digit=7):
    """Generate samples with gentler digit avoidance"""
    print(f"Generating {n_samples} samples with gentle {target_digit}-avoidance...")
    
    # Use gentler parameters
    samples, history = avoidance_system.sample_with_avoidance(
        n_samples=n_samples,
        start_timestep=500,  # Longer sampling for better quality
        alpha=0.01,          # Much gentler avoidance
        avoidance_window=(400, 100),  # Apply avoidance in a smaller window
        avoidance_frequency=10,       # Less frequent avoidance
        show_progress=True
    )
    return samples, history

def classify_samples(classifier, samples):
    """Classify samples to see which ones look like 7s"""
    with torch.no_grad():
        logits = classifier(samples)
        probabilities = torch.sigmoid(logits).cpu().numpy().flatten()
    return probabilities

def create_improved_visualization(normal_samples, avoidance_samples, normal_probs, avoidance_probs):
    """Create an improved comparison visualization"""
    n_samples = min(len(normal_samples), len(avoidance_samples))
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 10, figsize=(15, 8))
    fig.suptitle('Improved Digit Avoidance: Normal vs Gentle 7-Avoidance', fontsize=16)
    
    # Plot normal samples (top 2 rows)
    for i in range(min(20, n_samples)):
        row = i // 10
        col = i % 10
        
        # Normal samples
        img_normal = normal_samples[i].squeeze().cpu().numpy()
        axes[row, col].imshow(img_normal, cmap='gray')
        axes[row, col].set_title(f'P(7)={normal_probs[i]:.3f}', fontsize=8)
        axes[row, col].axis('off')
        
        # Avoidance samples  
        img_avoid = avoidance_samples[i].squeeze().cpu().numpy()
        axes[row + 2, col].imshow(img_avoid, cmap='gray')
        axes[row + 2, col].set_title(f'P(7)={avoidance_probs[i]:.3f}', fontsize=8)
        axes[row + 2, col].axis('off')
    
    # Add row labels
    fig.text(0.02, 0.75, 'Normal\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    fig.text(0.02, 0.25, 'Gentle 7-Avoidance\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, top=0.92)
    
    # Save the plot
    plt.savefig('improved_digit_avoidance.png', dpi=150, bbox_inches='tight')
    print("Improved visualization saved as 'improved_digit_avoidance.png'")
    
    return fig

def analyze_digit_distribution(samples, classifier):
    """Analyze what digits are actually generated"""
    probs = classify_samples(classifier, samples)
    
    # Count how many look like 7s vs not
    likely_7s = (probs > 0.5).sum()
    possible_7s = (probs > 0.1).sum()
    
    print(f"  Likely 7s (P > 0.5): {likely_7s}/{len(samples)}")
    print(f"  Possible 7s (P > 0.1): {possible_7s}/{len(samples)}")
    print(f"  Mean 7-probability: {probs.mean():.3f}")
    
    return probs

def print_improved_statistics(normal_probs, avoidance_probs):
    """Print improved comparison statistics"""
    print("\n" + "="*60)
    print("IMPROVED DIGIT AVOIDANCE ANALYSIS")
    print("="*60)
    
    print(f"\nNormal Sampling Analysis:")
    print(f"  Total samples: {len(normal_probs)}")
    print(f"  Mean P(7): {normal_probs.mean():.4f}")
    print(f"  Samples with P(7) > 0.5: {(normal_probs > 0.5).sum()}/{len(normal_probs)}")
    print(f"  Samples with P(7) > 0.1: {(normal_probs > 0.1).sum()}/{len(normal_probs)}")
    
    print(f"\nGentle 7-Avoidance Analysis:")
    print(f"  Total samples: {len(avoidance_probs)}")
    print(f"  Mean P(7): {avoidance_probs.mean():.4f}")
    print(f"  Samples with P(7) > 0.5: {(avoidance_probs > 0.5).sum()}/{len(avoidance_probs)}")
    print(f"  Samples with P(7) > 0.1: {(avoidance_probs > 0.1).sum()}/{len(avoidance_probs)}")
    
    print(f"\nComparative Analysis:")
    if normal_probs.mean() > 0:
        reduction = (1 - avoidance_probs.mean() / normal_probs.mean()) * 100
        print(f"  Relative probability reduction: {reduction:.1f}%")
    
    abs_reduction = (normal_probs.mean() - avoidance_probs.mean()) * 100
    print(f"  Absolute probability reduction: {abs_reduction:.4f} percentage points")
    
    # Check if images are still recognizable
    normal_quality = (normal_probs < 1.0).sum()  # Not completely saturated 
    avoid_quality = (avoidance_probs < 1.0).sum()   # Not completely saturated
    print(f"  Image quality preservation: {avoid_quality}/{normal_quality} samples maintained")

def main():
    print("Improved Digit Avoidance Visualization")
    print("=" * 45)
    
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    n_samples = 20
    
    # Load models
    print("\nLoading models...")
    diffusion_model = load_diffusion_model_only(device=device)
    avoidance_system = load_avoidance_system(device=device)
    
    # Generate normal samples
    normal_samples = generate_normal_samples(diffusion_model, n_samples, device)
    normal_probs = classify_samples(avoidance_system.classifier, normal_samples)
    
    # Generate gentle avoidance samples
    avoidance_samples, history = generate_gentle_avoidance_samples(avoidance_system, n_samples)
    avoidance_probs = classify_samples(avoidance_system.classifier, avoidance_samples)
    
    # Create visualization
    print("\nCreating improved visualization...")
    fig = create_improved_visualization(normal_samples, avoidance_samples, normal_probs, avoidance_probs)
    
    # Print statistics
    print_improved_statistics(normal_probs, avoidance_probs)
    
    print(f"\nImproved visualization complete! Check 'improved_digit_avoidance.png'")

if __name__ == "__main__":
    main()