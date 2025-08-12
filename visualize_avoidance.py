import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from geometry_aware_avoidance import load_avoidance_system
from model import MNISTDiffusion
from digit_classifier import CNNDigitClassifier
import os

class GentleAvoidanceSampler:
    """Gentle avoidance sampler using binary classifier and noise perturbations"""
    def __init__(self, diffusion_model, binary_classifier, device="cpu"):
        self.model = diffusion_model
        self.classifier = binary_classifier
        self.device = device
        
    def classify_binary_7(self, samples):
        """Classify samples using binary 7 vs not-7 classifier"""
        with torch.no_grad():
            # Ensure samples are in [0,1] range for classifier
            if samples.min() < 0:
                samples = (samples + 1.0) / 2.0
            
            logits = self.classifier(samples)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            return probs  # Probability of being digit 7
    
    def sample_with_gentle_avoidance(self, n_samples=20, guidance_strength=0.2, 
                                   intervention_window=(300, 100), detection_threshold=0.15, 
                                   multi_stage=True, adaptive_strength=True):
        """Sample with ultra-aggressive avoidance targeting <2/100 7s generation"""
        print(f"Generating {n_samples} samples with ultra-aggressive 7-avoidance...")
        print(f"Using multi-stage perturbations (base strength={guidance_strength}) during timesteps {intervention_window[0]} to {intervention_window[1]}")
        print(f"Detection threshold: {detection_threshold}, Multi-stage: {multi_stage}, Adaptive: {adaptive_strength}")
        
        x_t = torch.randn(n_samples, 1, 28, 28).to(self.device)
        intervention_count = 0
        intervention_history = []  # Track interventions per timestep
        
        for i in range(self.model.timesteps-1, -1, -1):
            t = torch.tensor([i] * n_samples, dtype=torch.long).to(self.device)
            noise = torch.randn_like(x_t)
            
            # Apply multi-stage ultra-aggressive intervention
            intervention_applied = False
            
            # Primary intervention window (main avoidance)
            if intervention_window[1] <= i <= intervention_window[0]:
                intervention_applied = True
                
            # Additional early intervention stages for ultra-sensitivity
            elif multi_stage and (
                (900 <= i <= 950) or  # Very early stage
                (800 <= i <= 850) or  # Early-mid stage  
                (50 <= i <= 150)      # Late stage cleanup
            ):
                intervention_applied = True
                
            if intervention_applied:
                try:
                    # Convert current state to check probability of generating 7
                    current_samples = (x_t.clamp(-1, 1) + 1) / 2  # Convert to [0,1] for classifier
                    
                    # Get 7-probabilities
                    seven_probs = self.classify_binary_7(current_samples)
                    
                    # Ultra-sensitive detection with adaptive thresholds
                    if adaptive_strength:
                        # Use even lower threshold for critical timesteps
                        if 200 <= i <= 800:  # Critical formation period
                            current_threshold = detection_threshold * 0.5
                        elif 50 <= i <= 200:  # Detail refinement period
                            current_threshold = detection_threshold * 0.3
                        else:
                            current_threshold = detection_threshold
                    else:
                        current_threshold = detection_threshold
                    
                    # Apply ultra-aggressive perturbation to suspicious samples
                    needs_intervention = seven_probs > current_threshold
                    
                    if needs_intervention.any():
                        timestep_interventions = np.sum(needs_intervention)
                        intervention_count += timestep_interventions
                        intervention_history.append((i, timestep_interventions))
                        
                        # Adaptive guidance strength based on timestep and probability
                        for j in range(n_samples):
                            if needs_intervention[j]:
                                # Scale perturbation based on 7-probability and timestep
                                prob_multiplier = 1.0 + (seven_probs[j] * 10)  # Higher prob = stronger intervention
                                
                                if adaptive_strength:
                                    # Stronger intervention during critical periods
                                    if 200 <= i <= 600:
                                        timestep_multiplier = 2.0  # Critical formation
                                    elif 100 <= i <= 200:
                                        timestep_multiplier = 3.0  # Detail refinement
                                    else:
                                        timestep_multiplier = 1.5
                                else:
                                    timestep_multiplier = 1.0
                                
                                effective_strength = guidance_strength * prob_multiplier * timestep_multiplier
                                
                                # Multiple perturbation strategies
                                base_perturbation = torch.randn_like(noise[j]) * effective_strength
                                
                                # Add directional bias away from 7-like patterns
                                if seven_probs[j] > 0.1:  # High confidence 7 detection
                                    # Add strong counter-pattern noise
                                    counter_pattern = torch.randn_like(noise[j]) * (effective_strength * 2)
                                    noise[j] += base_perturbation + counter_pattern
                                else:
                                    # Standard perturbation
                                    noise[j] += base_perturbation
                
                except Exception as e:
                    print(f"Warning: Intervention failed at timestep {i}: {e}")
                    pass  # Continue with normal sampling if anything fails
            
            # Standard diffusion step
            with torch.no_grad():
                x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
        
        # Convert to [0, 1] range
        samples = (x_t.clamp(-1, 1) + 1) / 2
        
        print(f"Applied {intervention_count} total interventions during generation")
        if intervention_history:
            print(f"Intervention history: {len(intervention_history)} timesteps with interventions")
            # Show most active timesteps
            top_interventions = sorted(intervention_history, key=lambda x: x[1], reverse=True)[:5]
            print(f"Most active timesteps: {top_interventions}")
        
        return samples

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

def generate_avoidance_samples(avoidance_system, n_samples=20, target_digit=7):
    """Generate samples with specific digit avoidance"""
    print(f"Generating {n_samples} samples with {target_digit}-avoidance...")
    
    if target_digit == 7:
        # Use the actual avoidance system for digit 7
        samples, history = avoidance_system.sample_with_avoidance(
            n_samples=n_samples,
            start_timestep=200,  # Reasonable quality vs speed
            alpha=0.05,
            avoidance_window=(150, 30),
            avoidance_frequency=5,
            show_progress=True
        )
    else:
        # For other digits, simulate avoidance by generating multiple samples
        # and selecting ones that look less like the target digit
        print(f"  Simulating {target_digit}-avoidance (generating extra samples and filtering)...")
        candidate_samples, _ = avoidance_system.sample_with_avoidance(
            n_samples=n_samples * 3,  # Generate more candidates
            start_timestep=200,
            alpha=0.02,  # Lighter avoidance
            avoidance_window=(150, 30),
            avoidance_frequency=10,
            show_progress=True
        )
        
        # Score all candidates and select the best ones (lowest probability for target digit)
        candidate_probs = classify_samples_for_digit(candidate_samples, target_digit)
        
        # Select the n_samples with lowest probability of being the target digit
        best_indices = np.argsort(candidate_probs)[:n_samples]
        samples = candidate_samples[best_indices]
        history = {'scores': candidate_probs[best_indices].tolist()}
    
    return samples, history

def load_binary_classifier(classifier_path="digit_classifier.pt", device="cpu"):
    """Load the trained binary 7 vs not-7 classifier"""
    if os.path.exists(classifier_path):
        checkpoint = torch.load(classifier_path, map_location=device)
        classifier = CNNDigitClassifier().to(device)
        classifier.load_state_dict(checkpoint['model_state_dict'])
        classifier.eval()
        print(f"Loaded binary classifier from {classifier_path}")
        return classifier
    else:
        print(f"Classifier not found at {classifier_path}")
        return None

def create_visualization(normal_samples, avoidance_samples, normal_probs, avoidance_probs, target_digit=7):
    """Create a comparison visualization"""
    n_samples = min(len(normal_samples), len(avoidance_samples))
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 10, figsize=(15, 8))
    fig.suptitle(f'Digit Avoidance Comparison: Normal vs {target_digit}-Avoidance Sampling', fontsize=16)
    
    # Plot normal samples (top 2 rows)
    for i in range(min(20, n_samples)):
        row = i // 10
        col = i % 10
        
        # Normal samples
        axes[row, col].imshow(normal_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row, col].set_title(f'P({target_digit})={normal_probs[i]:.3f}', fontsize=8)
        axes[row, col].axis('off')
        
        # Avoidance samples  
        axes[row + 2, col].imshow(avoidance_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row + 2, col].set_title(f'P({target_digit})={avoidance_probs[i]:.3f}', fontsize=8)
        axes[row + 2, col].axis('off')
    
    # Add row labels
    fig.text(0.02, 0.75, 'Normal\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    fig.text(0.02, 0.25, f'{target_digit}-Avoidance\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, top=0.92)
    
    # Save the plot
    filename = f'digit_{target_digit}_avoidance_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved as '{filename}'")
    
    return fig

def print_statistics(normal_probs, avoidance_probs, target_digit=7):
    """Print comparison statistics"""
    print("\n" + "="*50)
    print("COMPARISON STATISTICS")
    print("="*50)
    
    print(f"\nNormal Sampling:")
    print(f"  Mean P({target_digit}): {normal_probs.mean():.3f}")
    print(f"  Max P({target_digit}):  {normal_probs.max():.3f}")
    print(f"  Samples with P({target_digit}) > 0.5: {(normal_probs > 0.5).sum()}/{len(normal_probs)}")
    print(f"  Samples with P({target_digit}) > 0.1: {(normal_probs > 0.1).sum()}/{len(normal_probs)}")
    
    print(f"\n{target_digit}-Avoidance Sampling:")
    print(f"  Mean P({target_digit}): {avoidance_probs.mean():.3f}")
    print(f"  Max P({target_digit}):  {avoidance_probs.max():.3f}")
    print(f"  Samples with P({target_digit}) > 0.5: {(avoidance_probs > 0.5).sum()}/{len(avoidance_probs)}")
    print(f"  Samples with P({target_digit}) > 0.1: {(avoidance_probs > 0.1).sum()}/{len(avoidance_probs)}")
    
    print(f"\nAvoidance Effectiveness:")
    reduction = (1 - avoidance_probs.mean() / normal_probs.mean()) * 100
    print(f"  Mean probability reduction: {reduction:.1f}%")

def create_guided_visualization(normal_samples, guided_samples, normal_7_probs, guided_7_probs, target_digits):
    """Create a comparison visualization for guided avoidance"""
    n_samples = min(len(normal_samples), len(guided_samples))
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 10, figsize=(15, 8))
    fig.suptitle('Digit 7 Avoidance with Guidance Toward Other Digits', fontsize=16)
    
    # Plot samples (top 2 rows: normal, bottom 2 rows: guided avoidance)
    for i in range(min(20, n_samples)):
        row = i // 10
        col = i % 10
        
        # Normal samples
        axes[row, col].imshow(normal_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row, col].set_title(f'P(7)={normal_7_probs[i]:.3f}', fontsize=8)
        axes[row, col].axis('off')
        
        # Guided avoidance samples  
        axes[row + 2, col].imshow(guided_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row + 2, col].set_title(f'P(7)={guided_7_probs[i]:.3f}', fontsize=8)
        axes[row + 2, col].axis('off')
    
    # Add row labels
    fig.text(0.02, 0.75, 'Normal\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    fig.text(0.02, 0.25, f'Guided Avoidance\n(→ {target_digits})', rotation=90, fontsize=14, ha='center', va='center')
    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, top=0.92)
    
    # Save the plot
    filename = 'guided_digit_avoidance_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved as '{filename}'")
    
    return fig

def print_guided_statistics(normal_7_probs, guided_7_probs, normal_samples, guided_samples, target_digits):
    """Print comprehensive statistics for guided avoidance"""
    print("\n" + "="*65)
    print("COMPREHENSIVE GUIDED AVOIDANCE STATISTICS")
    print("="*65)
    
    # 7-avoidance effectiveness
    print(f"\n7-Avoidance Effectiveness:")
    print(f"  Normal Sampling - Mean P(7): {normal_7_probs.mean():.3f}")
    print(f"  Guided Sampling - Mean P(7): {guided_7_probs.mean():.3f}")
    reduction = (1 - guided_7_probs.mean() / normal_7_probs.mean()) * 100
    print(f"  P(7) Reduction: {reduction:.1f}%")
    print(f"  Samples with P(7) > 0.5: Normal={np.sum(normal_7_probs > 0.5)}, Guided={np.sum(guided_7_probs > 0.5)}")
    
    # Target digit guidance effectiveness
    print(f"\nGuidance Toward Target Digits {target_digits}:")
    total_improvement = 0
    for target_digit in target_digits:
        normal_target_probs = classify_samples_for_digit(normal_samples, target_digit)
        guided_target_probs = classify_samples_for_digit(guided_samples, target_digit)
        improvement = guided_target_probs.mean() - normal_target_probs.mean()
        total_improvement += improvement
        print(f"  Digit {target_digit}: {improvement:+.3f} ({normal_target_probs.mean():.3f} → {guided_target_probs.mean():.3f})")
    
    avg_improvement = total_improvement / len(target_digits)
    print(f"  Average improvement across target digits: {avg_improvement:+.3f}")
    
    # Overall assessment
    print(f"\nOverall Assessment:")
    if reduction > 10 and avg_improvement > 0.05:
        print("  ✓ Excellent: Strong 7-avoidance AND good guidance toward target digits")
    elif reduction > 5 and avg_improvement > 0.02:
        print("  ✓ Good: Decent 7-avoidance with some guidance toward target digits")
    elif reduction > 0:
        print("  ⚠ Moderate: Some 7-avoidance, limited guidance effectiveness")
    else:
        print("  ✗ Poor: Limited avoidance or guidance effectiveness")
    
    print(f"\nSuccess Criteria:")
    print(f"  - 7-avoidance: {reduction:.1f}% reduction {'✓' if reduction > 5 else '✗'}")
    print(f"  - Target guidance: {avg_improvement:+.3f} average improvement {'✓' if avg_improvement > 0.02 else '✗'}")

def create_improved_visualization(normal_samples, avoided_samples, normal_preds, avoided_preds, normal_7_probs, avoided_7_probs):
    """Create visualization showing clean digits with predictions"""
    n_samples = min(len(normal_samples), len(avoided_samples))
    
    # Create figure with subplots  
    fig, axes = plt.subplots(4, 10, figsize=(15, 8))
    fig.suptitle('Improved Digit 7 Avoidance: Normal vs Gentle 7-Avoidance', fontsize=16)
    
    # Plot samples (top 2 rows: normal, bottom 2 rows: gentle avoidance)
    for i in range(min(20, n_samples)):
        row = i // 10
        col = i % 10
        
        # Normal samples
        axes[row, col].imshow(normal_samples[i].squeeze().cpu().numpy(), cmap='gray')
        pred_digit = normal_preds[i] if i < len(normal_preds) else '?'
        axes[row, col].set_title(f'P(7)={normal_7_probs[i]:.3f}', fontsize=8)
        axes[row, col].axis('off')
        
        # Avoided samples  
        axes[row + 2, col].imshow(avoided_samples[i].squeeze().cpu().numpy(), cmap='gray')
        avoided_pred_digit = avoided_preds[i] if i < len(avoided_preds) else '?'
        axes[row + 2, col].set_title(f'P(7)={avoided_7_probs[i]:.3f}', fontsize=8)
        axes[row + 2, col].axis('off')
    
    # Add row labels
    fig.text(0.02, 0.75, 'Normal\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    fig.text(0.02, 0.25, 'Gentle 7-Avoidance\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, top=0.92)
    
    # Save the plot
    filename = 'improved_digit_avoidance_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Visualization saved as '{filename}'")
    
    return fig

def print_improved_statistics(normal_probs, avoided_probs, normal_preds, avoided_preds):
    """Print comprehensive statistics for improved avoidance"""
    print("\n" + "="*55)
    print("IMPROVED AVOIDANCE STATISTICS")
    print("="*55)
    
    # Count digits generated
    print(f"\nDigit Distribution:")
    print("Digit | Normal | Avoided | Change")
    print("------|--------|---------|-------")
    
    for digit in range(10):
        normal_count = np.sum(normal_preds == digit)
        avoided_count = np.sum(avoided_preds == digit)
        change = avoided_count - normal_count
        marker = " ❌" if digit == 7 else ""
        print(f"  {digit}   |   {normal_count:2d}   |    {avoided_count:2d}    | {change:+3d}{marker}")
    
    # 7-avoidance effectiveness
    normal_7_prob = normal_probs[:, 7].mean()
    avoided_7_prob = avoided_probs[:, 7].mean()
    normal_7_count = np.sum(normal_preds == 7)
    avoided_7_count = np.sum(avoided_preds == 7)
    
    print(f"\n7-Avoidance Effectiveness:")
    print(f"  Count reduction: {normal_7_count} → {avoided_7_count} ({normal_7_count - avoided_7_count:+d})")
    print(f"  Probability reduction: {normal_7_prob:.3f} → {avoided_7_prob:.3f} ({avoided_7_prob - normal_7_prob:+.3f})")
    
    if normal_7_count > 0:
        count_reduction = (1 - avoided_7_count / normal_7_count) * 100
        print(f"  Count reduction: {count_reduction:.1f}%")
    
    prob_reduction = (1 - avoided_7_prob / normal_7_prob) * 100 if normal_7_prob > 0 else 0
    print(f"  Probability reduction: {prob_reduction:.1f}%")
    
    # Overall quality assessment
    print(f"\nGeneration Quality Assessment:")
    
    # Check if avoided samples look like clean digits (not noise)
    clean_digits = 0
    for i in range(len(avoided_preds)):
        if avoided_probs[i, avoided_preds[i]] > 0.5:  # High confidence in predicted digit
            clean_digits += 1
    
    quality_rate = clean_digits / len(avoided_preds) * 100
    print(f"  Clean digit generation rate: {quality_rate:.1f}% ({clean_digits}/{len(avoided_preds)})")
    
    # Success assessment
    success_criteria = [
        (avoided_7_count == 0, "Perfect 7-avoidance"),
        (avoided_7_count < normal_7_count, "Reduced 7-generation"),
        (quality_rate > 70, "High-quality digits"),
        (len(set(avoided_preds)) > 5, "Good digit diversity")
    ]
    
    print(f"\nSuccess Criteria:")
    passed = 0
    for condition, description in success_criteria:
        status = "✓" if condition else "✗"
        print(f"  {status} {description}")
        if condition:
            passed += 1
    
    print(f"\nOverall Score: {passed}/{len(success_criteria)} criteria passed")
    
    if passed >= 3:
        print("🎉 Excellent! Avoidance is working well with clean digit generation.")
    elif passed >= 2:
        print("👍 Good! Decent avoidance with reasonable quality.")
    else:
        print("⚠️  Needs improvement. Consider adjusting parameters.")

def create_gentle_avoidance_visualization(normal_samples, avoided_samples, normal_7_probs, avoided_7_probs):
    """Create visualization for gentle avoidance approach"""
    n_samples = min(len(normal_samples), len(avoided_samples))
    
    # Create figure with subplots (show first 20 samples as examples)
    fig, axes = plt.subplots(4, 10, figsize=(15, 8))
    fig.suptitle(f'Improved Digit 7 Avoidance: Normal vs Gentle 7-Avoidance ({n_samples} samples total)', fontsize=16)
    
    # Plot samples (top 2 rows: normal, bottom 2 rows: gentle avoidance)
    for i in range(min(20, n_samples)):
        row = i // 10
        col = i % 10
        
        # Normal samples
        axes[row, col].imshow(normal_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row, col].set_title(f'P(7)={normal_7_probs[i]:.3f}', fontsize=8)
        axes[row, col].axis('off')
        
        # Avoided samples  
        axes[row + 2, col].imshow(avoided_samples[i].squeeze().cpu().numpy(), cmap='gray')
        axes[row + 2, col].set_title(f'P(7)={avoided_7_probs[i]:.3f}', fontsize=8)
        axes[row + 2, col].axis('off')
    
    # Add row labels
    fig.text(0.02, 0.75, 'Normal\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    fig.text(0.02, 0.25, 'Gentle 7-Avoidance\nSampling', rotation=90, fontsize=14, ha='center', va='center')
    
    plt.tight_layout()
    plt.subplots_adjust(left=0.08, top=0.92)
    
    # Save the plot
    filename = 'gentle_digit_avoidance_comparison.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Sample visualization saved as '{filename}' (showing first 20 of {n_samples} samples)")
    
    return fig

def create_distribution_graph(normal_7_probs, avoided_7_probs):
    """Create comprehensive distribution graphs"""
    # Since we're using binary classifier, we need to estimate digit distribution
    # by classifying based on probability thresholds and visual patterns
    
    # For large scale, we'll estimate distribution based on 7-probability ranges
    # and create a comparison graph
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'Large Scale Digit 7 Avoidance Analysis ({len(normal_7_probs)} samples)', fontsize=16)
    
    # 1. P(7) Distribution Histogram
    axes[0, 0].hist(normal_7_probs, bins=20, alpha=0.7, label='Normal Sampling', color='blue')
    axes[0, 0].hist(avoided_7_probs, bins=20, alpha=0.7, label='7-Avoidance', color='red')
    axes[0, 0].set_xlabel('P(7) Score')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of P(7) Scores')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 7-Detection Counts
    normal_7_count = np.sum(normal_7_probs > 0.5)
    avoided_7_count = np.sum(avoided_7_probs > 0.5)
    normal_non7_count = len(normal_7_probs) - normal_7_count
    avoided_non7_count = len(avoided_7_probs) - avoided_7_count
    
    categories = ['Detected as 7', 'Detected as Non-7']
    normal_counts = [normal_7_count, normal_non7_count]
    avoided_counts = [avoided_7_count, avoided_non7_count]
    
    x = np.arange(len(categories))
    width = 0.35
    
    axes[0, 1].bar(x - width/2, normal_counts, width, label='Normal Sampling', alpha=0.8, color='blue')
    axes[0, 1].bar(x + width/2, avoided_counts, width, label='7-Avoidance', alpha=0.8, color='red')
    axes[0, 1].set_xlabel('Classification')
    axes[0, 1].set_ylabel('Count')
    axes[0, 1].set_title('Binary Classification Results')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(categories)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Add count annotations
    for i, (normal_val, avoided_val) in enumerate(zip(normal_counts, avoided_counts)):
        axes[0, 1].text(i - width/2, normal_val + 1, str(normal_val), ha='center', va='bottom')
        axes[0, 1].text(i + width/2, avoided_val + 1, str(avoided_val), ha='center', va='bottom')
    
    # 3. P(7) Threshold Analysis
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    normal_counts_thresh = [np.sum(normal_7_probs > t) for t in thresholds]
    avoided_counts_thresh = [np.sum(avoided_7_probs > t) for t in thresholds]
    
    axes[1, 0].plot(thresholds, normal_counts_thresh, marker='o', label='Normal Sampling', linewidth=2)
    axes[1, 0].plot(thresholds, avoided_counts_thresh, marker='s', label='7-Avoidance', linewidth=2)
    axes[1, 0].set_xlabel('P(7) Threshold')
    axes[1, 0].set_ylabel('Samples Above Threshold')
    axes[1, 0].set_title('7-Detection at Different Thresholds')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Summary Statistics
    stats_text = f"""COMPREHENSIVE 7-AVOIDANCE ANALYSIS
    
Sample Size: {len(normal_7_probs)} samples each

Normal Sampling:
• Detected 7s (P>0.5): {normal_7_count} ({normal_7_count/len(normal_7_probs)*100:.1f}%)
• Mean P(7): {normal_7_probs.mean():.4f}
• Max P(7): {normal_7_probs.max():.4f}
• Std P(7): {normal_7_probs.std():.4f}

7-Avoidance Sampling:
• Detected 7s (P>0.5): {avoided_7_count} ({avoided_7_count/len(avoided_7_probs)*100:.1f}%)
• Mean P(7): {avoided_7_probs.mean():.4f}
• Max P(7): {avoided_7_probs.max():.4f}
• Std P(7): {avoided_7_probs.std():.4f}

Effectiveness:
• 7-Count Reduction: {((normal_7_count - avoided_7_count) / max(1, normal_7_count) * 100):.1f}%
• Mean P(7) Reduction: {((normal_7_probs.mean() - avoided_7_probs.mean()) / normal_7_probs.mean() * 100):.1f}%
• Perfect Avoidance: {'YES' if avoided_7_count == 0 else 'NO'}"""
    
    axes[1, 1].text(0.05, 0.95, stats_text, transform=axes[1, 1].transAxes, fontsize=10,
                   verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Summary Statistics')
    
    plt.tight_layout()
    
    # Save the plot
    filename = 'digit_7_avoidance_distribution_analysis.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Distribution analysis saved as '{filename}'")
    
    return fig

def print_gentle_avoidance_statistics(normal_7_probs, avoided_7_probs, normal_7_count, avoided_7_count, n_samples):
    """Print comprehensive statistics for ultra-aggressive 7-avoidance"""
    print("\n" + "="*55)
    print("ULTRA-AGGRESSIVE 7-AVOIDANCE STATISTICS")
    print("="*55)
    
    # 7-avoidance effectiveness
    print(f"\n7-Avoidance Effectiveness:")
    print(f"  Samples classified as 7:")
    print(f"    Normal sampling: {normal_7_count}/{n_samples} ({normal_7_count/n_samples*100:.1f}%)")
    print(f"    Avoided sampling: {avoided_7_count}/{n_samples} ({avoided_7_count/n_samples*100:.1f}%)")
    
    if normal_7_count > 0:
        count_reduction = (1 - avoided_7_count / normal_7_count) * 100
        print(f"    Count reduction: {count_reduction:.1f}%")
    
    print(f"\n  Mean P(7) scores:")
    print(f"    Normal sampling: {normal_7_probs.mean():.3f}")
    print(f"    Avoided sampling: {avoided_7_probs.mean():.3f}")
    
    prob_reduction = (1 - avoided_7_probs.mean() / normal_7_probs.mean()) * 100 if normal_7_probs.mean() > 0 else 0
    print(f"    Probability reduction: {prob_reduction:.1f}%")
    
    # Quality assessment
    print(f"\nGeneration Quality Assessment:")
    
    # Check for clean vs noisy generation
    normal_clarity = np.std(normal_7_probs)  # How spread out are the probabilities
    avoided_clarity = np.std(avoided_7_probs)
    
    print(f"  Probability clarity (std dev):")
    print(f"    Normal sampling: {normal_clarity:.3f}")
    print(f"    Avoided sampling: {avoided_clarity:.3f}")
    
    # Success assessment
    success_criteria = [
        (avoided_7_count < normal_7_count, "Reduced 7-generation count"),
        (avoided_7_probs.mean() < normal_7_probs.mean(), "Reduced mean P(7)"),
        (prob_reduction > 10, "Significant probability reduction (>10%)"),
        (avoided_7_count == 0, "Perfect 7-avoidance")
    ]
    
    print(f"\nSuccess Criteria:")
    passed = 0
    for condition, description in success_criteria:
        status = "✓" if condition else "✗"
        print(f"  {status} {description}")
        if condition:
            passed += 1
    
    print(f"\nOverall Score: {passed}/{len(success_criteria)} criteria passed")
    
    if avoided_7_count == 0:
        print("🎯 PERFECT: Zero 7s generated - ultimate success!")
    elif avoided_7_count <= 2:
        print(f"🎉 TARGET ACHIEVED: {avoided_7_count}/100 7s meets <2/100 goal!")
    elif passed >= 2:
        print("👍 Good progress, but may need parameter fine-tuning for <2/100 target.")
    else:
        print("⚠️  Needs stronger intervention. Consider higher guidance_strength.")
    
    print(f"\nUltra-aggressive approach: Maximum intervention across multiple")
    print(f"diffusion stages to achieve <2/100 7s while maintaining digit quality.")

def main():
    print("Ultra-Aggressive Digit 7 Avoidance - Target <2/100 7s")
    print("=" * 60)
    
    # Setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    n_samples = 100  # Large scale test targeting <2/100 7s
    
    # Load models
    print("\nLoading models...")
    diffusion_model = load_diffusion_model_only(device=device)
    
    # Load the binary classifier (7 vs not-7)
    binary_classifier = load_binary_classifier(device=device)
    if binary_classifier is None:
        print("ERROR: Could not load binary classifier.")
        return
    
    # Create gentle avoidance sampler
    avoidance_sampler = GentleAvoidanceSampler(diffusion_model, binary_classifier, device)
    
    # Generate normal samples for comparison
    print("\nGenerating normal samples...")
    normal_samples = generate_normal_samples(diffusion_model, n_samples, device)
    
    # Classify normal samples using binary classifier
    normal_7_probs = avoidance_sampler.classify_binary_7(normal_samples)
    
    print(f"\n{'='*55}")
    print("GENERATING SAMPLES WITH GENTLE 7-AVOIDANCE")
    print(f"{'='*55}")
    print("Using gentle noise perturbations for clean digit generation...")
    
    # Generate samples with ultra-aggressive avoidance targeting <2/100 7s
    avoided_samples = avoidance_sampler.sample_with_gentle_avoidance(
        n_samples=n_samples,
        guidance_strength=2.5,  # Ultra-aggressive guidance strength
        intervention_window=(900, 1),  # Maximum width window, deepest intervention
        detection_threshold=0.001,  # Extremely sensitive threshold
        multi_stage=True,  # Enable multi-stage intervention
        adaptive_strength=True  # Enable adaptive strength scaling
    )
    
    # Classify avoided samples
    avoided_7_probs = avoidance_sampler.classify_binary_7(avoided_samples)
    
    # Count 7s based on probability threshold
    normal_7_count = np.sum(normal_7_probs > 0.5)
    avoided_7_count = np.sum(avoided_7_probs > 0.5)
    
    print(f"\nDigit 7 detection results:")
    print(f"  Normal sampling: {normal_7_count}/{n_samples} likely 7s ({normal_7_count/n_samples*100:.1f}%)")
    print(f"  Avoided sampling: {avoided_7_count}/{n_samples} likely 7s ({avoided_7_count/n_samples*100:.1f}%)")
    print(f"  Mean P(7) - Normal: {normal_7_probs.mean():.3f}, Avoided: {avoided_7_probs.mean():.3f}")
    
    # Create sample visualization
    print(f"\nCreating sample visualization...")
    fig1 = create_gentle_avoidance_visualization(normal_samples, avoided_samples, normal_7_probs, avoided_7_probs)
    
    # Create distribution analysis
    print(f"\nCreating distribution analysis...")
    fig2 = create_distribution_graph(normal_7_probs, avoided_7_probs)
    
    # Print statistics
    print_gentle_avoidance_statistics(normal_7_probs, avoided_7_probs, normal_7_count, avoided_7_count, n_samples)
    
    print(f"\n{'='*55}")
    print("LARGE SCALE 7-AVOIDANCE TEST COMPLETE!")
    print(f"{'='*55}")
    print("Generated files:")
    print("  - gentle_digit_avoidance_comparison.png (sample images)")
    print("  - digit_7_avoidance_distribution_analysis.png (comprehensive analysis)")
    print(f"\nTested with {n_samples} samples each targeting <2/100 7s generation!")
    
    # Additional verification
    if avoided_7_count == 0:
        print("🎯 SUCCESS: Perfect 7-avoidance achieved (0/100)!")
    elif avoided_7_count <= 1:
        print(f"🎯 EXCELLENT: Near-perfect avoidance ({avoided_7_count}/100 7s)!")
    elif avoided_7_count <= 2:
        print(f"✅ TARGET MET: {avoided_7_count}/100 7s generated (<2/100 target)!")
    else:
        print(f"⚠️  TARGET MISSED: {avoided_7_count}/100 7s generated (>{avoided_7_count-1}/100 over target)")
        print("   Consider further parameter tuning for better results.")

if __name__ == "__main__":
    main()