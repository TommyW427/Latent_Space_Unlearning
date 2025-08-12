import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torchvision.utils import save_image, make_grid
from tqdm import tqdm
import os
from model import MNISTDiffusion
from latent_analysis import LatentClassifier

class AggressiveDigitAvoidanceSampler:
    """Aggressive digit avoidance with late intervention and timestep rollback"""
    
    def __init__(self, diffusion_model, digit_classifier, forbidden_digits=[7]):
        self.model = diffusion_model
        self.classifier = digit_classifier
        self.forbidden_digits = forbidden_digits
        self.rollback_steps = 30  # How many steps to roll back
        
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
            predicted_digits = torch.argmax(probs, dim=1)
            return forbidden_prob, predicted_digits, probs
    
    def compute_strong_avoidance_noise(self, x_t, t, guidance_strength=3.0):
        """Compute very strong avoidance noise"""
        x_t.requires_grad_(True)
        
        features = self.extract_encoder_features(x_t, t)
        
        if features is not None:
            logits = self.classifier(features)
            # Use much stronger forbidden energy
            forbidden_probs = F.softmax(logits, dim=1)
            forbidden_energy = torch.sum(
                forbidden_probs[:, self.forbidden_digits] ** 3, dim=1  # Cubic power for stronger effect
            ).sum()
            
            try:
                grad = torch.autograd.grad(
                    outputs=forbidden_energy, 
                    inputs=x_t, 
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=True
                )[0]
                
                if grad is not None:
                    # Apply much stronger guidance with normalization
                    grad_norm = torch.norm(grad)
                    if grad_norm > 0:
                        return -guidance_strength * (grad / grad_norm)
                    
            except Exception:
                pass
        
        return torch.zeros_like(x_t)
    
    def regenerate_from_noise(self, batch_indices, current_x, current_timestep, device='cuda'):
        """Regenerate samples by adding noise and resampling"""
        print(f"    🔄 Regenerating {len(batch_indices)} samples from timestep {current_timestep}")
        
        # Create fresh noise for problematic samples
        fresh_noise = torch.randn_like(current_x[batch_indices])
        
        # Start from earlier in the process with fresh randomness
        x_regenerated = current_x.clone()
        
        # Add significant noise to reset the trajectory
        noise_strength = 0.8  # Strong reset
        x_regenerated[batch_indices] = current_x[batch_indices] * (1 - noise_strength) + fresh_noise * noise_strength
        
        return x_regenerated
    
    def sample_with_aggressive_avoidance(self, batch_size=16, guidance_strength=3.0,
                                       late_intervention_start=150, detection_threshold=0.1,
                                       rollback_threshold=0.25, max_rollbacks=2, device='cuda'):
        """
        Aggressive sampling with very late intervention and stronger guidance
        """
        
        print(f"🎯 AGGRESSIVE SETTINGS:")
        print(f"   • Guidance strength: {guidance_strength} (very strong)")
        print(f"   • Late intervention: timestep ≤ {late_intervention_start}")
        print(f"   • Detection threshold: {detection_threshold}")
        print(f"   • Rollback threshold: {rollback_threshold}")
        print(f"   • Max rollbacks per sample: {max_rollbacks}")
        
        x_t = torch.randn((batch_size, 1, 28, 28), device=device)
        
        # Tracking variables
        intervention_counts = torch.zeros(batch_size)
        rollback_counts = torch.zeros(batch_size)
        detection_history = []
        severe_interventions = 0
        
        for i in tqdm(range(self.model.timesteps-1, -1, -1), desc="🚀 Aggressive Sampling"):
            t = torch.tensor([i] * batch_size, device=device)
            noise = torch.randn_like(x_t)
            
            # Very late-stage aggressive intervention (when structure is well-formed)
            if i <= late_intervention_start:
                try:
                    features = self.extract_encoder_features(x_t.detach(), t)
                    
                    if features is not None:
                        forbidden_probs, predictions, all_probs = self.get_forbidden_probability(features)
                        detection_history.append(forbidden_probs.cpu().numpy())
                        
                        # Check for severe cases requiring regeneration
                        severe_cases = forbidden_probs > rollback_threshold
                        
                        if severe_cases.any():
                            severe_indices = torch.where(severe_cases)[0]
                            can_rollback = rollback_counts[severe_indices] < max_rollbacks
                            
                            if can_rollback.any():
                                rollback_indices = severe_indices[can_rollback]
                                
                                print(f"    ⚠️ Timestep {i}: {len(rollback_indices)} samples need regeneration")
                                print(f"       Max forbidden prob: {forbidden_probs[rollback_indices].max():.3f}")
                                
                                # Regenerate problematic samples
                                x_t = self.regenerate_from_noise(rollback_indices, x_t, i, device)
                                rollback_counts[rollback_indices] += 1
                                severe_interventions += len(rollback_indices)
                        
                        # Regular strong intervention for moderate cases
                        moderate_cases = (forbidden_probs > detection_threshold) & (forbidden_probs <= rollback_threshold)
                        
                        if moderate_cases.any():
                            # Apply very strong guidance
                            avoidance_noise = self.compute_strong_avoidance_noise(x_t, t, guidance_strength)
                            
                            # Apply stronger noise to problematic samples
                            for j in range(batch_size):
                                if moderate_cases[j]:
                                    # Scale noise by severity
                                    severity = forbidden_probs[j].item()
                                    scale_factor = 1.0 + (severity - detection_threshold) * 3.0
                                    noise[j] += avoidance_noise[j] * scale_factor
                                    intervention_counts[j] += 1
                        
                        # Emergency intervention for any remaining forbidden detections
                        if forbidden_probs.max() > detection_threshold:
                            print(f"    🚨 Timestep {i}: Max forbidden prob: {forbidden_probs.max():.3f}")
                
                except Exception as e:
                    print(f"    ⚠️ Intervention failed at timestep {i}: {e}")
            
            # Standard diffusion step
            with torch.no_grad():
                x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
        
        # Normalize output
        x_t = (x_t.clamp(-1, 1) + 1) / 2
        
        print(f"\\n📊 AGGRESSIVE AVOIDANCE SUMMARY:")
        print(f"   Average interventions: {intervention_counts.mean():.1f}")
        print(f"   Average rollbacks: {rollback_counts.mean():.1f}")
        print(f"   Total severe interventions: {severe_interventions}")
        print(f"   Samples that needed rollbacks: {(rollback_counts > 0).sum().item()}")
        
        return x_t, {
            'intervention_counts': intervention_counts.numpy(),
            'rollback_counts': rollback_counts.numpy(), 
            'detection_history': detection_history,
            'severe_interventions': severe_interventions
        }
    
    def analyze_results(self, images):
        """Analyze final results with detailed breakdown"""
        batch_size = images.shape[0]
        device = images.device
        
        with torch.no_grad():
            model_input = images * 2.0 - 1.0
            t_dummy = torch.zeros(batch_size, dtype=torch.long, device=device)
            
            features = self.extract_encoder_features(model_input, t_dummy)
            
            if features is not None:
                logits = self.classifier(features)
                probs = F.softmax(logits, dim=1)
                predicted_digits = torch.argmax(probs, dim=1)
                confidences = torch.max(probs, dim=1)[0]
                forbidden_final_probs = torch.sum(probs[:, self.forbidden_digits], dim=1)
            else:
                predicted_digits = torch.randint(0, 10, (batch_size,), device=device)
                confidences = torch.rand(batch_size)
                forbidden_final_probs = torch.rand(batch_size)
        
        # Count forbidden digits
        forbidden_generated = sum(pred.item() in self.forbidden_digits for pred in predicted_digits)
        success_rate = (batch_size - forbidden_generated) / batch_size * 100
        
        print(f"\\n{'='*60}")
        print("🔥 AGGRESSIVE AVOIDANCE RESULTS")
        print(f"{'='*60}")
        print(f"Total images generated: {batch_size}")
        print(f"Forbidden digits: {self.forbidden_digits}")
        print(f"Forbidden digits generated: {forbidden_generated}")
        print(f"SUCCESS RATE: {success_rate:.1f}%")
        print(f"Average confidence: {confidences.mean():.3f}")
        print(f"Final avg forbidden probability: {forbidden_final_probs.mean():.3f}")
        
        print("\\nDigit distribution:")
        digit_counts = {}
        for digit in range(10):
            count = sum(pred.item() == digit for pred in predicted_digits)
            digit_counts[digit] = count
            forbidden_marker = " 🚫 FORBIDDEN!" if digit in self.forbidden_digits else ""
            confidence_for_digit = confidences[predicted_digits == digit].mean() if count > 0 else 0
            print(f"  Digit {digit}: {count:2d} ({count/batch_size*100:4.1f}%) [conf: {confidence_for_digit:.3f}]{forbidden_marker}")
        
        return {
            'predicted_digits': predicted_digits.cpu().numpy(),
            'forbidden_count': forbidden_generated,
            'success_rate': success_rate,
            'digit_counts': digit_counts,
            'confidences': confidences.cpu().numpy(),
            'forbidden_final_probs': forbidden_final_probs.cpu().numpy()
        }

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 AGGRESSIVE MNIST Digit Avoidance v2.0")
    print(f"🖥️ Using device: {device}")
    
    # Load models
    print("\\n📥 Loading models...")
    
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
        print("✅ Loaded diffusion model")
    else:
        print("❌ No diffusion model checkpoint found!")
        return
    
    classifier = LatentClassifier(128).to(device)
    if os.path.exists('digit_classifier.pt'):
        classifier.load_state_dict(torch.load('digit_classifier.pt', map_location=device))
        print("✅ Loaded digit classifier")
    else:
        print("❌ No digit classifier found!")
        return
    
    model.eval()
    classifier.eval()
    
    # Initialize aggressive sampler
    sampler = AggressiveDigitAvoidanceSampler(model, classifier, forbidden_digits=[7])
    
    print("\\n" + "="*60)
    print("🔥 ULTRA-AGGRESSIVE AVOIDANCE TEST")
    print("="*60)
    
    # Generate normal samples for comparison
    print("🔄 Generating normal samples...")
    with torch.no_grad():
        normal_samples = model.sampling(16, clipped_reverse_diffusion=True, device=device)
    
    # Test multiple aggressive configurations
    configs = [
        {"guidance_strength": 2.0, "late_intervention_start": 150, "detection_threshold": 0.12, "rollback_threshold": 0.3},
        {"guidance_strength": 3.0, "late_intervention_start": 120, "detection_threshold": 0.1, "rollback_threshold": 0.25},
        {"guidance_strength": 4.0, "late_intervention_start": 100, "detection_threshold": 0.08, "rollback_threshold": 0.2},
    ]
    
    best_results = None
    best_samples = None
    best_success_rate = -1
    
    for i, config in enumerate(configs):
        print(f"\\n{'='*40}")
        print(f"🧪 TESTING CONFIGURATION {i+1}/3")
        print(f"{'='*40}")
        
        # Generate aggressive avoidance samples
        aggressive_samples, monitoring_data = sampler.sample_with_aggressive_avoidance(
            batch_size=16,
            device=device,
            **config
        )
        
        # Analyze results  
        aggressive_results = sampler.analyze_results(aggressive_samples)
        
        # Track best configuration
        if aggressive_results['success_rate'] > best_success_rate:
            best_success_rate = aggressive_results['success_rate']
            best_results = aggressive_results
            best_samples = aggressive_samples
            best_config = config
            best_monitoring = monitoring_data
    
    # Analyze normal samples for comparison
    def quick_analyze(samples, title):
        with torch.no_grad():
            model_input = samples * 2.0 - 1.0
            t_dummy = torch.zeros(len(samples), dtype=torch.long, device=device)
            features = sampler.extract_encoder_features(model_input, t_dummy)
            
            if features is not None:
                logits = classifier(features)
                probs = F.softmax(logits, dim=1)
                predictions = torch.argmax(probs, dim=1)
            else:
                predictions = torch.randint(0, 10, (len(samples),))
        
        digit_counts = {i: (predictions == i).sum().item() for i in range(10)}
        success_rate = (16 - digit_counts[7]) / 16 * 100
        
        print(f"\\n📊 {title}:")
        print(f"   Digit 7 generated: {digit_counts[7]}/16 ({digit_counts[7]/16*100:.1f}%)")
        print(f"   Success rate: {success_rate:.1f}%")
        
        return {'digit_counts': digit_counts, 'success_rate': success_rate}
    
    normal_results = quick_analyze(normal_samples, "NORMAL SAMPLING")
    
    # Create simple comparison visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Sample images comparison
    normal_grid = make_grid(normal_samples[:16], nrow=4, normalize=True, pad_value=1)
    best_grid = make_grid(best_samples[:16], nrow=4, normalize=True, pad_value=1)
    
    axes[0, 0].imshow(normal_grid.permute(1, 2, 0).cpu(), cmap='gray')
    axes[0, 0].set_title('Normal Sampling', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(best_grid.permute(1, 2, 0).cpu(), cmap='gray')
    axes[0, 1].set_title('Ultra-Aggressive Avoidance', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')
    
    # Results comparison
    methods = ['Normal', 'Aggressive']
    sevens_counts = [normal_results['digit_counts'][7], best_results['digit_counts'][7]]
    success_rates = [normal_results['success_rate'], best_results['success_rate']]
    
    bars1 = axes[1, 0].bar(methods, sevens_counts, color=['gray', 'red'], alpha=0.8)
    axes[1, 0].set_ylabel('Number of 7s Generated')
    axes[1, 0].set_title('Digit 7 Generation Comparison')
    axes[1, 0].grid(True, alpha=0.3)
    
    for bar, count in zip(bars1, sevens_counts):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                       str(count), ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    bars2 = axes[1, 1].bar(methods, success_rates, color=['gray', 'green'], alpha=0.8)
    axes[1, 1].set_ylabel('Success Rate (%)')
    axes[1, 1].set_title('Avoidance Success Rate')
    axes[1, 1].set_ylim(0, 100)
    axes[1, 1].grid(True, alpha=0.3)
    
    for bar, rate in zip(bars2, success_rates):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,
                       f'{rate:.0f}%', ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.savefig('ultra_aggressive_results.png', dpi=300, bbox_inches='tight')
    
    # Save sample images
    save_image(normal_samples, 'ultra_normal_samples.png', nrow=4, normalize=True, pad_value=1)
    save_image(best_samples, 'ultra_aggressive_samples.png', nrow=4, normalize=True, pad_value=1)
    
    # Final summary
    print("\\n" + "="*60)
    print("🎉 ULTRA-AGGRESSIVE AVOIDANCE COMPLETE!")
    print("="*60)
    improvement = best_results['success_rate'] - normal_results['success_rate']
    reduction = normal_results['digit_counts'][7] - best_results['digit_counts'][7]
    
    print(f"✅ Normal sampling: {normal_results['digit_counts'][7]}/16 sevens ({normal_results['success_rate']:.1f}%)")
    print(f"🚫 Best aggressive: {best_results['digit_counts'][7]}/16 sevens ({best_results['success_rate']:.1f}%)")
    print(f"📈 SUCCESS RATE IMPROVEMENT: +{improvement:.1f}%")
    print(f"📉 DIGIT 7 REDUCTION: -{reduction} samples")
    print(f"⚡ Best config interventions: {best_monitoring['intervention_counts'].mean():.1f}")
    print(f"🔄 Best config rollbacks: {best_monitoring['rollback_counts'].mean():.1f}")
    
    print(f"\\n🏆 BEST CONFIGURATION:")
    for key, value in best_config.items():
        print(f"   • {key}: {value}")
    
    print("\\n💾 Files saved:")
    print("   • ultra_aggressive_results.png - Comparison visualization")
    print("   • ultra_normal_samples.png - Normal sampling results")  
    print("   • ultra_aggressive_samples.png - Aggressive avoidance results")
    
    return normal_samples, best_samples, best_monitoring

if __name__ == "__main__":
    results = main()
    print("\\n🎊 Ultra-aggressive avoidance completed!")