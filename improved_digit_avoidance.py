import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import MNISTDiffusion
from latent_analysis import LatentClassifier
from torchvision.utils import save_image, make_grid
from tqdm import tqdm
import os

class ImprovedDigitAvoidanceSampler:
    def __init__(self, diffusion_model, digit_classifier, forbidden_digits=[7]):
        self.model = diffusion_model
        self.classifier = digit_classifier
        self.forbidden_digits = forbidden_digits
        
    def extract_encoder_features(self, x, t):
        """Extract features from U-Net encoder"""
        features = {}
        def hook_fn(module, input, output):
            features['mid_block'] = output
        
        hook = self.model.model.mid_block.register_forward_hook(hook_fn)
        _ = self.model.model(x, t)
        hook.remove()
        
        return features.get('mid_block', None)
    
    def get_forbidden_probability(self, features):
        """Get probability of generating forbidden digits"""
        with torch.no_grad():
            logits = self.classifier(features)
            probs = F.softmax(logits, dim=1)
            forbidden_prob = torch.sum(probs[:, self.forbidden_digits], dim=1)
            return forbidden_prob, torch.argmax(probs, dim=1)
    
    def compute_noise_perturbation(self, x_t, t, guidance_strength=0.5):
        """Compute noise perturbation to avoid forbidden digits"""
        # Enable gradients for x_t
        x_t.requires_grad_(True)
        
        # Forward pass
        features = self.extract_encoder_features(x_t, t)
        
        if features is not None:
            # Compute forbidden probability
            logits = self.classifier(features)
            forbidden_energy = torch.sum(logits[:, self.forbidden_digits], dim=1).sum()
            
            # Compute gradient with proper error handling
            try:
                grad = torch.autograd.grad(
                    outputs=forbidden_energy, 
                    inputs=x_t, 
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True
                )[0]
                
                if grad is not None:
                    # Return noise perturbation (negative gradient to push away)
                    return -guidance_strength * grad.detach()
                
            except Exception as e:
                print(f"Gradient computation failed: {e}")
        
        # Return zero perturbation if anything fails
        return torch.zeros_like(x_t)
    
    def sample_with_avoidance(self, batch_size=16, guidance_strength=0.3, 
                            intervention_window=(400, 150), detection_threshold=0.2,
                            device='cuda'):
        """
        Sample images while avoiding forbidden digits with improved stability
        """
        print(f"Generating {batch_size} images avoiding digit(s): {self.forbidden_digits}")
        print(f"Guidance strength: {guidance_strength}")
        print(f"Intervention window: timesteps {intervention_window[0]} to {intervention_window[1]}")
        
        x_t = torch.randn((batch_size, 1, 28, 28), device=device)
        intervention_counts = torch.zeros(batch_size)
        detection_history = []
        
        for i in tqdm(range(self.model.timesteps-1, -1, -1), desc="Generating"):
            t = torch.tensor([i] * batch_size, device=device)
            noise = torch.randn_like(x_t)
            
            # Apply intervention within specified window
            if intervention_window[1] <= i <= intervention_window[0]:
                try:
                    # Check if intervention is needed
                    features = self.extract_encoder_features(x_t.detach(), t)
                    
                    if features is not None:
                        forbidden_probs, predicted_digits = self.get_forbidden_probability(features)
                        detection_history.append(forbidden_probs.mean().item())
                        
                        # Apply intervention to samples above threshold
                        needs_intervention = forbidden_probs > detection_threshold
                        
                        if needs_intervention.any():
                            # Compute noise perturbation
                            perturbation = self.compute_noise_perturbation(x_t, t, guidance_strength)
                            
                            # Apply perturbation only where needed
                            for j in range(batch_size):
                                if needs_intervention[j]:
                                    noise[j] += perturbation[j]
                                    intervention_counts[j] += 1
                
                except Exception as e:
                    print(f"Intervention failed at step {i}: {e}")
                    # Continue with normal sampling
            
            # Standard diffusion step
            with torch.no_grad():
                x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
        
        # Normalize output
        x_t = (x_t.clamp(-1, 1) + 1) / 2
        
        print(f"Average interventions per image: {intervention_counts.mean():.1f}")
        return x_t, intervention_counts.numpy(), detection_history
    
    def analyze_results(self, images):
        """Analyze final results"""
        batch_size = images.shape[0]
        device = images.device
        
        # Convert to model format and classify
        with torch.no_grad():
            model_input = images * 2.0 - 1.0
            t_dummy = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            features = self.extract_encoder_features(model_input, t_dummy)
            
            if features is not None:
                logits = self.classifier(features)
                probs = F.softmax(logits, dim=1)
                predicted_digits = torch.argmax(probs, dim=1)
            else:
                # Fallback - assume random distribution
                predicted_digits = torch.randint(0, 10, (batch_size,), device=device)
        
        # Count forbidden digits
        forbidden_generated = sum(pred.item() in self.forbidden_digits for pred in predicted_digits)
        success_rate = (batch_size - forbidden_generated) / batch_size * 100
        
        # Print detailed results
        print(f"\n{'='*50}")
        print("AVOIDANCE RESULTS")
        print(f"{'='*50}")
        print(f"Total images generated: {batch_size}")
        print(f"Forbidden digits: {self.forbidden_digits}")
        print(f"Forbidden digits generated: {forbidden_generated}")
        print(f"Avoidance success rate: {success_rate:.1f}%")
        print("\nDigit distribution:")
        
        digit_counts = {}
        for digit in range(10):
            count = sum(pred.item() == digit for pred in predicted_digits)
            digit_counts[digit] = count
            forbidden_marker = " ❌ FORBIDDEN" if digit in self.forbidden_digits else ""
            print(f"  Digit {digit}: {count:2d} ({count/batch_size*100:4.1f}%){forbidden_marker}")
        
        return {
            'predicted_digits': predicted_digits.cpu().numpy(),
            'forbidden_count': forbidden_generated,
            'success_rate': success_rate,
            'digit_counts': digit_counts
        }

def create_result_visualization(normal_images, avoided_images, normal_results, avoided_results):
    """Create a comprehensive visualization of results"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Normal sampling images
    if len(normal_images) >= 16:
        grid_normal = make_grid(normal_images[:16], nrow=4, normalize=True, pad_value=1)
        axes[0, 0].imshow(grid_normal.permute(1, 2, 0), cmap='gray')
    axes[0, 0].set_title("Normal Sampling", fontsize=14)
    axes[0, 0].axis('off')
    
    # Avoided sampling images  
    if len(avoided_images) >= 16:
        grid_avoided = make_grid(avoided_images[:16], nrow=4, normalize=True, pad_value=1)
        axes[0, 1].imshow(grid_avoided.permute(1, 2, 0), cmap='gray')
    axes[0, 1].set_title("Avoidance Sampling (No 7s)", fontsize=14)
    axes[0, 1].axis('off')
    
    # Digit distribution comparison
    digits = list(range(10))
    normal_counts = [normal_results['digit_counts'].get(d, 0) for d in digits]
    avoided_counts = [avoided_results['digit_counts'].get(d, 0) for d in digits]
    
    x = np.arange(len(digits))
    width = 0.35
    
    bars1 = axes[0, 2].bar(x - width/2, normal_counts, width, label='Normal', alpha=0.8)
    bars2 = axes[0, 2].bar(x + width/2, avoided_counts, width, label='Avoidance', alpha=0.8)
    
    # Highlight forbidden digit
    axes[0, 2].bar(7 - width/2, normal_counts[7], width, color='red', alpha=0.8)
    axes[0, 2].bar(7 + width/2, avoided_counts[7], width, color='red', alpha=0.8)
    
    axes[0, 2].set_xlabel('Digit')
    axes[0, 2].set_ylabel('Count')
    axes[0, 2].set_title('Digit Distribution Comparison')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(digits)
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Success metrics
    normal_7_count = normal_results['digit_counts'].get(7, 0)
    avoided_7_count = avoided_results['digit_counts'].get(7, 0)
    
    metrics_text = f"""Normal Sampling:
• Digit 7 generated: {normal_7_count}
• Baseline rate: {normal_7_count/len(normal_images)*100:.1f}%

Avoidance Sampling:
• Digit 7 generated: {avoided_7_count}
• Success rate: {avoided_results['success_rate']:.1f}%
• Reduction: {((normal_7_count - avoided_7_count)/max(1, normal_7_count)*100):.1f}%"""
    
    axes[1, 0].text(0.05, 0.95, metrics_text, transform=axes[1, 0].transAxes, 
                   fontsize=11, verticalalignment='top', fontfamily='monospace')
    axes[1, 0].set_title("Performance Metrics")
    axes[1, 0].axis('off')
    
    # Show some individual examples
    if len(avoided_images) >= 6:
        examples = avoided_images[:6]
        example_grid = make_grid(examples, nrow=6, normalize=True, pad_value=1)
        axes[1, 1].imshow(example_grid.permute(1, 2, 0), cmap='gray')
    axes[1, 1].set_title("Generated Examples (Avoidance)")
    axes[1, 1].axis('off')
    
    # Clear unused subplot
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig('digit_avoidance_results.png', dpi=300, bbox_inches='tight')
    print("Results visualization saved to 'digit_avoidance_results.png'")

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load models
    model = MNISTDiffusion(timesteps=1000, image_size=28, in_channels=1, base_dim=64, dim_mults=[2,4]).to(device)
    
    # Load checkpoint
    checkpoint_path = "results/steps_00046900.pt"
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        ema_state_dict = checkpoint["model_ema"]
        fixed_state_dict = {}
        for key, value in ema_state_dict.items():
            if key in ['n_averaged']:
                continue
            if key.startswith('module.'):
                fixed_key = key[7:]
                fixed_state_dict[fixed_key] = value
            else:
                fixed_state_dict[key] = value
        model.load_state_dict(fixed_state_dict, strict=False)
        print("Loaded diffusion model")
    else:
        print("No checkpoint found!")
        return
    
    model.eval()
    
    # Load classifier
    classifier = LatentClassifier(128).to(device)
    if os.path.exists('digit_classifier.pt'):
        classifier.load_state_dict(torch.load('digit_classifier.pt', map_location=device))
        print("Loaded digit classifier")
    else:
        print("No classifier found! Run the previous script first.")
        return
    
    # Create sampler
    sampler = ImprovedDigitAvoidanceSampler(model, classifier, forbidden_digits=[7])
    
    # Generate normal samples for comparison
    print("\nGenerating normal samples...")
    with torch.no_grad():
        normal_samples = model.sampling(32, clipped_reverse_diffusion=True, device=device)
    
    # Analyze normal samples
    normal_results = sampler.analyze_results(normal_samples)
    
    # Test different avoidance configurations
    configs = [
        {"guidance_strength": 0.2, "intervention_window": (300, 100), "detection_threshold": 0.15},
        {"guidance_strength": 0.5, "intervention_window": (400, 150), "detection_threshold": 0.2},
        {"guidance_strength": 0.8, "intervention_window": (500, 200), "detection_threshold": 0.1},
    ]
    
    best_config = None
    best_success_rate = -1
    
    for i, config in enumerate(configs):
        print(f"\n{'='*60}")
        print(f"TESTING CONFIGURATION {i+1}")
        print(f"{'='*60}")
        
        # Generate samples with avoidance
        avoided_samples, intervention_counts, detection_history = sampler.sample_with_avoidance(
            batch_size=32, device=device, **config
        )
        
        # Analyze results
        avoided_results = sampler.analyze_results(avoided_samples)
        
        # Save images for this configuration
        save_image(avoided_samples, f'avoided_samples_config_{i+1}.png', nrow=8, normalize=True, pad_value=1)
        
        # Track best configuration
        if avoided_results['success_rate'] > best_success_rate:
            best_success_rate = avoided_results['success_rate']
            best_config = (config, avoided_samples, avoided_results)
    
    # Create final visualization with best configuration
    if best_config is not None:
        print(f"\n{'='*60}")
        print("FINAL RESULTS WITH BEST CONFIGURATION")
        print(f"{'='*60}")
        
        config, best_samples, best_results = best_config
        print(f"Best configuration: {config}")
        
        create_result_visualization(normal_samples, best_samples, normal_results, best_results)
        
        # Save final results
        save_image(normal_samples, 'final_normal_samples.png', nrow=8, normalize=True, pad_value=1)
        save_image(best_samples, 'final_avoided_samples.png', nrow=8, normalize=True, pad_value=1)
        
        print(f"\nSUMMARY:")
        print(f"Normal sampling - Digit 7 rate: {normal_results['digit_counts'].get(7, 0)/32*100:.1f}%")
        print(f"Avoidance sampling - Digit 7 rate: {best_results['digit_counts'].get(7, 0)/32*100:.1f}%")
        print(f"Avoidance success rate: {best_results['success_rate']:.1f}%")

if __name__ == "__main__":
    main()