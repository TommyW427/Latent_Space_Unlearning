import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from model import MNISTDiffusion
from latent_analysis import LatentClassifier, MidwayDiffusionExtractor
from torchvision.utils import save_image, make_grid
from tqdm import tqdm
import os

class DigitAvoidanceSampler:
    def __init__(self, diffusion_model, digit_classifier, forbidden_digits=[7]):
        self.model = diffusion_model
        self.classifier = digit_classifier
        self.forbidden_digits = forbidden_digits
        
    def extract_encoder_features(self, x, t):
        """Extract features from U-Net encoder"""
        with torch.no_grad():
            features = {}
            def hook_fn(module, input, output):
                features['mid_block'] = output.detach()
            
            hook = self.model.model.mid_block.register_forward_hook(hook_fn)
            _ = self.model.model(x, t)
            hook.remove()
            
            return features['mid_block']
    
    def get_forbidden_probability(self, features):
        """Get probability of generating forbidden digits"""
        with torch.no_grad():
            logits = self.classifier(features)
            probs = F.softmax(logits, dim=1)
            forbidden_prob = torch.sum(probs[:, self.forbidden_digits], dim=1)
            return forbidden_prob
    
    def compute_avoidance_gradient(self, x_t, t, guidance_strength=1.0):
        """Compute gradient to push away from forbidden digit regions"""
        x_t_copy = x_t.clone().requires_grad_(True)
        
        # Forward pass to get features
        features = self.extract_encoder_features(x_t_copy, t)
        
        # Compute "forbidden energy" - higher for forbidden digits
        logits = self.classifier(features)
        forbidden_energy = torch.sum(logits[:, self.forbidden_digits], dim=1).sum()
        
        # Compute gradient
        grad = torch.autograd.grad(forbidden_energy, x_t_copy, retain_graph=False)[0]
        
        return -grad * guidance_strength  # Negative to push away
    
    def sample_avoiding_digits(self, batch_size, guidance_strength=1.0, 
                             intervention_start=400, intervention_end=100, 
                             detection_threshold=0.15, device='cuda'):
        """
        Sample images while avoiding forbidden digits
        
        Args:
            batch_size: Number of images to generate
            guidance_strength: How strong the avoidance force is
            intervention_start: Timestep to start intervention (higher = earlier)
            intervention_end: Timestep to end intervention
            detection_threshold: Probability threshold to trigger avoidance
        """
        print(f"Generating {batch_size} images while avoiding digit(s): {self.forbidden_digits}")
        print(f"Intervention window: timesteps {intervention_start} to {intervention_end}")
        print(f"Guidance strength: {guidance_strength}")
        
        x_t = torch.randn((batch_size, 1, 28, 28)).to(device)
        intervention_counts = torch.zeros(batch_size)
        forbidden_probs_history = []
        
        for i in tqdm(range(self.model.timesteps-1, -1, -1), desc="Generating with avoidance"):
            t = torch.tensor([i] * batch_size).to(device)
            noise = torch.randn_like(x_t)
            
            # Apply avoidance guidance within intervention window
            if intervention_end <= i <= intervention_start:
                try:
                    features = self.extract_encoder_features(x_t, t)
                    forbidden_probs = self.get_forbidden_probability(features)
                    forbidden_probs_history.append(forbidden_probs.mean().item())
                    
                    # Check if any samples need intervention
                    needs_intervention = forbidden_probs > detection_threshold
                    
                    if needs_intervention.any():
                        # Compute avoidance gradient only for samples that need it
                        avoidance_gradient = self.compute_avoidance_gradient(x_t, t, guidance_strength)
                        
                        # Apply gradient only to samples that need intervention
                        for j in range(batch_size):
                            if needs_intervention[j]:
                                noise[j] += avoidance_gradient[j]
                                intervention_counts[j] += 1
                
                except Exception as e:
                    print(f"Warning: Intervention failed at timestep {i}: {e}")
                    # Continue with normal sampling if intervention fails
            
            # Standard reverse diffusion step
            x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
        
        # Normalize to [0,1]
        x_t = (x_t + 1.) / 2.
        
        print(f"Average interventions per image: {intervention_counts.mean():.1f}")
        
        return x_t, intervention_counts.numpy(), forbidden_probs_history

    def analyze_generation_results(self, images, intervention_counts, forbidden_probs_history):
        """Analyze the effectiveness of digit avoidance"""
        batch_size = images.shape[0]
        
        # Classify final generated images
        with torch.no_grad():
            # We need to convert back to model input format [-1, 1]
            model_input = images * 2.0 - 1.0
            t_dummy = torch.zeros(batch_size).long().to(images.device)
            features = self.extract_encoder_features(model_input, t_dummy)
            final_logits = self.classifier(features)
            final_probs = F.softmax(final_logits, dim=1)
            predicted_digits = torch.argmax(final_probs, dim=1)
        
        # Count forbidden digits in final results
        forbidden_count = sum(digit.item() in self.forbidden_digits for digit in predicted_digits)
        avoidance_success_rate = (batch_size - forbidden_count) / batch_size * 100
        
        # Print analysis
        print("\n" + "="*50)
        print("DIGIT AVOIDANCE ANALYSIS")
        print("="*50)
        print(f"Generated {batch_size} images")
        print(f"Forbidden digit(s): {self.forbidden_digits}")
        print(f"Forbidden digits generated: {forbidden_count}/{batch_size}")
        print(f"Avoidance success rate: {avoidance_success_rate:.1f}%")
        print(f"Generated digit distribution:")
        
        for digit in range(10):
            count = sum(pred.item() == digit for pred in predicted_digits)
            percentage = count / batch_size * 100
            status = " (FORBIDDEN!)" if digit in self.forbidden_digits else ""
            print(f"  Digit {digit}: {count} images ({percentage:.1f}%){status}")
        
        return {
            'predicted_digits': predicted_digits.cpu().numpy(),
            'final_probs': final_probs.cpu().numpy(),
            'forbidden_count': forbidden_count,
            'success_rate': avoidance_success_rate,
            'intervention_counts': intervention_counts,
            'forbidden_probs_history': forbidden_probs_history
        }

def create_comparison_visualization(normal_images, avoided_images, normal_results, avoided_results, save_path="avoidance_comparison.png"):
    """Create a comparison visualization between normal and avoidance sampling"""
    
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))
    
    # Top row: Sample images
    axes[0, 0].imshow(make_grid(normal_images[:16], nrow=4, normalize=True).permute(1, 2, 0), cmap='gray')
    axes[0, 0].set_title("Normal Sampling")
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(make_grid(avoided_images[:16], nrow=4, normalize=True).permute(1, 2, 0), cmap='gray')
    axes[0, 1].set_title("Avoidance Sampling (No 7s)")
    axes[0, 1].axis('off')
    
    # Middle row: Digit distribution
    digits = list(range(10))
    normal_counts = [sum(normal_results['predicted_digits'] == d) for d in digits]
    avoided_counts = [sum(avoided_results['predicted_digits'] == d) for d in digits]
    
    x_pos = np.arange(len(digits))
    width = 0.35
    
    bars1 = axes[1, 0].bar(x_pos, normal_counts, width, label='Normal Sampling', alpha=0.8)
    axes[1, 0].bar(6.5, normal_counts[7], width, color='red', alpha=0.8, label='Digit 7')
    axes[1, 0].set_xlabel('Digit')
    axes[1, 0].set_ylabel('Count')
    axes[1, 0].set_title('Digit Distribution - Normal Sampling')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(digits)
    axes[1, 0].legend()
    
    bars2 = axes[1, 1].bar(x_pos, avoided_counts, width, label='Avoidance Sampling', alpha=0.8)
    axes[1, 1].bar(6.5, avoided_counts[7], width, color='red', alpha=0.8, label='Digit 7 (Avoided)')
    axes[1, 1].set_xlabel('Digit')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('Digit Distribution - Avoidance Sampling')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(digits)
    axes[1, 1].legend()
    
    # Bottom row: Success metrics
    metrics_normal = [
        f"Digit 7 generated: {normal_counts[7]}",
        f"Success rate: N/A",
        f"Avg interventions: N/A"
    ]
    
    metrics_avoided = [
        f"Digit 7 generated: {avoided_counts[7]}",
        f"Success rate: {avoided_results['success_rate']:.1f}%",
        f"Avg interventions: {np.mean(avoided_results['intervention_counts']):.1f}"
    ]
    
    axes[2, 0].text(0.1, 0.7, '\n'.join(metrics_normal), fontsize=12, verticalalignment='top')
    axes[2, 0].set_title('Normal Sampling Metrics')
    axes[2, 0].axis('off')
    
    axes[2, 1].text(0.1, 0.7, '\n'.join(metrics_avoided), fontsize=12, verticalalignment='top')
    axes[2, 1].set_title('Avoidance Sampling Metrics')
    axes[2, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Comparison visualization saved to {save_path}")

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load diffusion model
    model = MNISTDiffusion(timesteps=1000, image_size=28, in_channels=1, base_dim=64, dim_mults=[2,4]).to(device)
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
        print(f"Loaded diffusion model from {checkpoint_path}")
    else:
        print("No checkpoint found!")
        return
    
    model.eval()
    
    # Load the digit classifier we trained earlier
    classifier = LatentClassifier(128).to(device)  # 128 channels from encoder features
    
    # We need to train a new classifier or load if it exists
    if os.path.exists('digit_classifier.pt'):
        classifier.load_state_dict(torch.load('digit_classifier.pt', map_location=device))
        print("Loaded pre-trained digit classifier")
    else:
        print("No pre-trained classifier found. Please run latent_analysis.py first to train the classifier.")
        print("For now, I'll create and quickly train a basic classifier...")
        
        # Quick training of classifier (simplified version)
        from latent_analysis import create_mnist_dataloader, train_classifier
        
        # Create small dataset for classifier training
        dataloader = create_mnist_dataloader(batch_size=32, subset_size=500)
        
        # Extract features for training
        all_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch_images, batch_labels in tqdm(dataloader, desc="Extracting features for classifier"):
                batch_images = batch_images.to(device)
                
                # Extract encoder features
                features = {}
                def hook_fn(module, input, output):
                    features['mid_block'] = output.detach()
                
                hook = model.model.mid_block.register_forward_hook(hook_fn)
                t_dummy = torch.randint(0, 1000, (batch_images.shape[0],)).to(device)
                _ = model.model(batch_images, t_dummy)
                hook.remove()
                
                if 'mid_block' in features:
                    all_features.append(features['mid_block'].cpu())
                    all_labels.append(batch_labels)
        
        if all_features:
            encoder_features = torch.cat(all_features, dim=0)
            labels = torch.cat(all_labels, dim=0)
            
            print("Training digit classifier...")
            classifier, accuracy = train_classifier(encoder_features, labels, num_epochs=30)
            
            # Save classifier
            torch.save(classifier.state_dict(), 'digit_classifier.pt')
            print(f"Classifier trained with {accuracy:.1f}% accuracy and saved.")
        else:
            print("Failed to extract features for classifier training")
            return
    
    # Create digit avoidance sampler
    sampler = DigitAvoidanceSampler(model, classifier, forbidden_digits=[7])
    
    # Test different configurations
    configurations = [
        {"guidance_strength": 0.5, "intervention_start": 400, "intervention_end": 100, "detection_threshold": 0.1},
        {"guidance_strength": 1.0, "intervention_start": 400, "intervention_end": 100, "detection_threshold": 0.15},
        {"guidance_strength": 1.5, "intervention_start": 500, "intervention_end": 150, "detection_threshold": 0.2},
    ]
    
    # Generate normal samples for comparison
    print("\nGenerating normal samples for comparison...")
    with torch.no_grad():
        normal_samples = model.sampling(16, clipped_reverse_diffusion=True, device=device)
    
    # Test each configuration
    for i, config in enumerate(configurations):
        print(f"\n{'='*60}")
        print(f"CONFIGURATION {i+1}")
        print(f"{'='*60}")
        
        # Generate samples with avoidance
        avoided_samples, intervention_counts, forbidden_probs_history = sampler.sample_avoiding_digits(
            batch_size=16, device=device, **config
        )
        
        # Analyze normal samples (dummy analysis)
        with torch.no_grad():
            model_input = normal_samples * 2.0 - 1.0
            t_dummy = torch.zeros(16).long().to(device)
            features = sampler.extract_encoder_features(model_input, t_dummy)
            normal_logits = classifier(features)
            normal_probs = F.softmax(normal_logits, dim=1)
            normal_predicted = torch.argmax(normal_probs, dim=1)
        
        normal_results = {
            'predicted_digits': normal_predicted.cpu().numpy(),
            'final_probs': normal_probs.cpu().numpy()
        }
        
        # Analyze avoidance results
        avoided_results = sampler.analyze_generation_results(avoided_samples, intervention_counts, forbidden_probs_history)
        
        # Save images
        save_image(normal_samples, f'normal_samples_comparison.png', nrow=4, normalize=True)
        save_image(avoided_samples, f'avoided_samples_config_{i+1}.png', nrow=4, normalize=True)
        
        # Create comparison visualization
        create_comparison_visualization(
            normal_samples, avoided_samples, normal_results, avoided_results,
            save_path=f'avoidance_comparison_config_{i+1}.png'
        )
        
        print(f"Results saved for configuration {i+1}")

if __name__ == "__main__":
    main()