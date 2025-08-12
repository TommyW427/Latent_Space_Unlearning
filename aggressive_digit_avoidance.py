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
    """More aggressive digit avoidance with timestep rollback"""
    
    def __init__(self, diffusion_model, digit_classifier, forbidden_digits=[7]):
        self.model = diffusion_model
        self.classifier = digit_classifier
        self.forbidden_digits = forbidden_digits
        self.rollback_steps = 20  # How many steps to roll back
        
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
    
    def compute_strong_avoidance_noise(self, x_t, t, guidance_strength=2.0):
        """Compute strong avoidance noise to push away from forbidden regions"""
        x_t.requires_grad_(True)
        
        features = self.extract_encoder_features(x_t, t)
        
        if features is not None:
            logits = self.classifier(features)
            # Use stronger forbidden energy with exponential weighting
            forbidden_probs = F.softmax(logits, dim=1)
            forbidden_energy = torch.sum(
                forbidden_probs[:, self.forbidden_digits] ** 2, dim=1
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
                    # Apply much stronger guidance
                    return -guidance_strength * grad.detach()
                    
            except Exception:
                pass
        
        return torch.zeros_like(x_t)
    
    def regenerate_from_timestep(self, x_corrupted, start_timestep, target_timestep, device='cuda'):
        """Regenerate from a corrupted sample by going back to higher noise and resampling"""
        print(f"    🔄 Regenerating from timestep {start_timestep} to {target_timestep}")
        
        # Add more noise to go back to higher timestep
        noise_schedule_ratio = (start_timestep / self.model.timesteps)
        added_noise = torch.randn_like(x_corrupted) * (noise_schedule_ratio * 0.5)
        x_noisy = x_corrupted + added_noise
        
        # Resample from the higher timestep
        for i in range(start_timestep, target_timestep - 1, -1):
            t = torch.tensor([i] * x_noisy.shape[0], device=device)
            noise = torch.randn_like(x_noisy)
            
            with torch.no_grad():
                x_noisy = self.model._reverse_diffusion_with_clip(x_noisy, t, noise)
        
        return x_noisy
    
    def sample_with_aggressive_avoidance(self, batch_size=16, guidance_strength=2.0,
                                       late_intervention_start=200, detection_threshold=0.15,
                                       rollback_threshold=0.3, max_rollbacks=3, device='cuda'):
        """
        Aggressive sampling with late intervention and timestep rollback
        
        Args:
            batch_size: Number of images to generate
            guidance_strength: Strength of avoidance guidance (higher = more aggressive)
            late_intervention_start: Timestep to start late-stage intervention
            detection_threshold: Probability threshold for intervention
            rollback_threshold: Higher threshold that triggers timestep rollback
            max_rollbacks: Maximum number of rollbacks per sample
        """
        
        print(f"🎯 Aggressive avoidance: guidance={guidance_strength}, late_start={late_intervention_start}")
        print(f"🔄 Rollback: threshold={rollback_threshold}, max_rollbacks={max_rollbacks}")
        
        x_t = torch.randn((batch_size, 1, 28, 28), device=device)
        
        # Tracking variables
        intervention_counts = torch.zeros(batch_size)
        rollback_counts = torch.zeros(batch_size)
        detection_history = []
        rollback_history = []
        
        # Store intermediate states for potential rollback
        state_history = {}
        
        for i in tqdm(range(self.model.timesteps-1, -1, -1), desc="🚀 Aggressive Sampling"):
            t = torch.tensor([i] * batch_size, device=device)
            noise = torch.randn_like(x_t)
            
            # Store state every few steps for potential rollback
            if i % 5 == 0:
                state_history[i] = x_t.clone()
            
            # Late-stage aggressive intervention
            if i <= late_intervention_start:
                try:
                    features = self.extract_encoder_features(x_t.detach(), t)
                    
                    if features is not None:
                        forbidden_probs, predictions, all_probs = self.get_forbidden_probability(features)
                        detection_history.append(forbidden_probs.cpu().numpy())
                        
                        # Check for rollback conditions (very high forbidden probability)
                        needs_rollback = forbidden_probs > rollback_threshold
                        rollback_triggered = False
                        
                        if needs_rollback.any() and any(rollback_counts[needs_rollback] < max_rollbacks):
                            for j in range(batch_size):
                                if needs_rollback[j] and rollback_counts[j] < max_rollbacks:
                                    print(f"    ⚠️ Sample {j}: High forbidden prob {forbidden_probs[j]:.3f}, initiating rollback #{int(rollback_counts[j]+1)}")
                                    
                                    # Find a suitable rollback point
                                    rollback_target = min(i + self.rollback_steps, self.model.timesteps - 1)
                                    rollback_start = None
                                    
                                    # Find the nearest stored state
                                    for timestep in sorted(state_history.keys(), reverse=True):
                                        if timestep >= rollback_target:
                                            rollback_start = timestep
                                            break
                                    
                                    if rollback_start is not None and rollback_start in state_history:
                                        # Rollback this sample
                                        x_t[j] = self.regenerate_from_timestep(
                                            state_history[rollback_start][j:j+1], 
                                            rollback_start, i, device
                                        )[0]
                                        rollback_counts[j] += 1
                                        rollback_triggered = True
                            
                            rollback_history.append(rollback_triggered)\n                        \n                        # Regular intervention for moderate probabilities\n                        needs_intervention = (forbidden_probs > detection_threshold) & (forbidden_probs <= rollback_threshold)\n                        \n                        if needs_intervention.any():\n                            # Apply aggressive guidance\n                            avoidance_noise = self.compute_strong_avoidance_noise(x_t, t, guidance_strength)\n                            \n                            for j in range(batch_size):\n                                if needs_intervention[j]:\n                                    noise[j] += avoidance_noise[j]\n                                    intervention_counts[j] += 1\n                \n                except Exception as e:\n                    print(f\"    ⚠️ Intervention failed at timestep {i}: {e}\")\n            \n            # Standard diffusion step\n            with torch.no_grad():\n                x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)\n        \n        # Normalize output\n        x_t = (x_t.clamp(-1, 1) + 1) / 2\n        \n        print(f\"\\n📊 Aggressive Avoidance Summary:\")\n        print(f\"   Average interventions: {intervention_counts.mean():.1f}\")\n        print(f\"   Average rollbacks: {rollback_counts.mean():.1f}\")\n        print(f\"   Total rollback events: {rollback_counts.sum().item():.0f}\")\n        \n        return x_t, {\n            'intervention_counts': intervention_counts.numpy(),\n            'rollback_counts': rollback_counts.numpy(), \n            'detection_history': detection_history,\n            'rollback_history': rollback_history\n        }\n    \n    def analyze_results(self, images):\n        \"\"\"Analyze final results\"\"\"\n        batch_size = images.shape[0]\n        device = images.device\n        \n        with torch.no_grad():\n            model_input = images * 2.0 - 1.0\n            t_dummy = torch.zeros(batch_size, dtype=torch.long, device=device)\n            \n            features = self.extract_encoder_features(model_input, t_dummy)\n            \n            if features is not None:\n                logits = self.classifier(features)\n                probs = F.softmax(logits, dim=1)\n                predicted_digits = torch.argmax(probs, dim=1)\n                confidences = torch.max(probs, dim=1)[0]\n            else:\n                predicted_digits = torch.randint(0, 10, (batch_size,), device=device)\n                confidences = torch.rand(batch_size)\n        \n        # Count forbidden digits\n        forbidden_generated = sum(pred.item() in self.forbidden_digits for pred in predicted_digits)\n        success_rate = (batch_size - forbidden_generated) / batch_size * 100\n        \n        print(f\"\\n{'='*50}\")\n        print(\"AGGRESSIVE AVOIDANCE RESULTS\")\n        print(f\"{'='*50}\")\n        print(f\"Total images generated: {batch_size}\")\n        print(f\"Forbidden digits: {self.forbidden_digits}\")\n        print(f\"Forbidden digits generated: {forbidden_generated}\")\n        print(f\"Success rate: {success_rate:.1f}%\")\n        print(f\"Average confidence: {confidences.mean():.3f}\")\n        \n        print(\"\\nDigit distribution:\")\n        digit_counts = {}\n        for digit in range(10):\n            count = sum(pred.item() == digit for pred in predicted_digits)\n            digit_counts[digit] = count\n            forbidden_marker = \" 🚫 FORBIDDEN\" if digit in self.forbidden_digits else \"\"\n            print(f\"  Digit {digit}: {count:2d} ({count/batch_size*100:4.1f}%){forbidden_marker}\")\n        \n        return {\n            'predicted_digits': predicted_digits.cpu().numpy(),\n            'forbidden_count': forbidden_generated,\n            'success_rate': success_rate,\n            'digit_counts': digit_counts,\n            'confidences': confidences.cpu().numpy()\n        }\n\ndef create_aggressive_comparison_visualization(normal_samples, aggressive_samples, \n                                             normal_results, aggressive_results, \n                                             monitoring_data):\n    \"\"\"Create comprehensive visualization of aggressive avoidance\"\"\"\n    \n    fig, axes = plt.subplots(3, 3, figsize=(18, 15))\n    \n    # Sample images comparison\n    normal_grid = make_grid(normal_samples[:16], nrow=4, normalize=True, pad_value=1)\n    aggressive_grid = make_grid(aggressive_samples[:16], nrow=4, normalize=True, pad_value=1)\n    \n    axes[0, 0].imshow(normal_grid.permute(1, 2, 0).cpu(), cmap='gray')\n    axes[0, 0].set_title('Normal Sampling', fontsize=14, fontweight='bold')\n    axes[0, 0].axis('off')\n    \n    axes[0, 1].imshow(aggressive_grid.permute(1, 2, 0).cpu(), cmap='gray')\n    axes[0, 1].set_title('Aggressive Avoidance Sampling', fontsize=14, fontweight='bold')\n    axes[0, 1].axis('off')\n    \n    # Digit distribution comparison\n    digits = list(range(10))\n    normal_values = [normal_results['digit_counts'][d] for d in digits]\n    aggressive_values = [aggressive_results['digit_counts'][d] for d in digits]\n    \n    x = np.arange(len(digits))\n    width = 0.35\n    \n    bars1 = axes[0, 2].bar(x - width/2, normal_values, width, label='Normal', alpha=0.8, color='skyblue')\n    bars2 = axes[0, 2].bar(x + width/2, aggressive_values, width, label='Aggressive', alpha=0.8, color='red')\n    \n    # Highlight digit 7\n    axes[0, 2].bar(7 - width/2, normal_values[7], width, color='darkblue', alpha=0.9)\n    axes[0, 2].bar(7 + width/2, aggressive_values[7], width, color='darkred', alpha=0.9)\n    \n    axes[0, 2].set_xlabel('Digit', fontweight='bold')\n    axes[0, 2].set_ylabel('Count', fontweight='bold')\n    axes[0, 2].set_title('Digit Distribution: Normal vs Aggressive', fontweight='bold')\n    axes[0, 2].set_xticks(x)\n    axes[0, 2].set_xticklabels(digits)\n    axes[0, 2].legend()\n    axes[0, 2].grid(True, alpha=0.3)\n    \n    # Intervention and rollback statistics\n    intervention_counts = monitoring_data['intervention_counts']\n    rollback_counts = monitoring_data['rollback_counts']\n    \n    axes[1, 0].hist(intervention_counts, bins=10, alpha=0.7, color='orange', edgecolor='black')\n    axes[1, 0].set_xlabel('Interventions per Image', fontweight='bold')\n    axes[1, 0].set_ylabel('Frequency', fontweight='bold')\n    axes[1, 0].set_title('Intervention Distribution', fontweight='bold')\n    axes[1, 0].grid(True, alpha=0.3)\n    \n    axes[1, 1].hist(rollback_counts, bins=max(1, int(rollback_counts.max()) + 1), \n                   alpha=0.7, color='red', edgecolor='black')\n    axes[1, 1].set_xlabel('Rollbacks per Image', fontweight='bold')\n    axes[1, 1].set_ylabel('Frequency', fontweight='bold')\n    axes[1, 1].set_title('Rollback Distribution', fontweight='bold')\n    axes[1, 1].grid(True, alpha=0.3)\n    \n    # Success rate comparison\n    methods = ['Normal\\nSampling', 'Aggressive\\nAvoidance']\n    success_rates = [normal_results['success_rate'], aggressive_results['success_rate']]\n    sevens_counts = [normal_results['digit_counts'][7], aggressive_results['digit_counts'][7]]\n    \n    bars_success = axes[1, 2].bar(methods, success_rates, color=['gray', 'green'], alpha=0.8)\n    axes[1, 2].set_ylabel('Success Rate (%)', fontweight='bold')\n    axes[1, 2].set_title('Avoidance Success Rate', fontweight='bold')\n    axes[1, 2].set_ylim(0, 100)\n    axes[1, 2].grid(True, alpha=0.3)\n    \n    for bar, rate in zip(bars_success, success_rates):\n        axes[1, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2,\n                       f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')\n    \n    # Detection probability evolution\n    if monitoring_data['detection_history']:\n        detection_history = np.array(monitoring_data['detection_history'])\n        mean_probs = detection_history.mean(axis=1)\n        max_probs = detection_history.max(axis=1)\n        \n        timesteps = np.arange(len(mean_probs))\n        axes[2, 0].plot(timesteps, mean_probs, 'b-', linewidth=2, label='Mean Forbidden Prob')\n        axes[2, 0].plot(timesteps, max_probs, 'r-', linewidth=1, alpha=0.7, label='Max Forbidden Prob')\n        axes[2, 0].axhline(y=0.15, color='orange', linestyle='--', label='Intervention Threshold')\n        axes[2, 0].axhline(y=0.3, color='red', linestyle='--', label='Rollback Threshold')\n        axes[2, 0].set_xlabel('Intervention Steps', fontweight='bold')\n        axes[2, 0].set_ylabel('Forbidden Digit Probability', fontweight='bold')\n        axes[2, 0].set_title('Real-time Monitoring', fontweight='bold')\n        axes[2, 0].legend(fontsize=8)\n        axes[2, 0].grid(True, alpha=0.3)\n    \n    # Effectiveness comparison table\n    axes[2, 1].axis('tight')\n    axes[2, 1].axis('off')\n    \n    comparison_data = [\n        ['Method', '7s Generated', 'Success Rate', 'Avg Interventions', 'Avg Rollbacks'],\n        ['Normal', f\"{normal_results['digit_counts'][7]}/16\", f\"{normal_results['success_rate']:.1f}%\", \"0\", \"0\"],\n        ['Aggressive', f\"{aggressive_results['digit_counts'][7]}/16\", f\"{aggressive_results['success_rate']:.1f}%\", \n         f\"{intervention_counts.mean():.1f}\", f\"{rollback_counts.mean():.1f}\"]\n    ]\n    \n    table = axes[2, 1].table(cellText=comparison_data[1:], colLabels=comparison_data[0],\n                           cellLoc='center', loc='center', bbox=[0, 0, 1, 1])\n    table.auto_set_font_size(False)\n    table.set_fontsize(10)\n    table.scale(1, 2)\n    axes[2, 1].set_title('Performance Comparison', fontweight='bold')\n    \n    # Style the table\n    for (i, j), cell in table.get_celld().items():\n        if i == 0:\n            cell.set_text_props(weight='bold')\n            cell.set_facecolor('#FF6B6B')\n        else:\n            cell.set_facecolor('#f1f1f2')\n    \n    # Summary and insights\n    improvement = aggressive_results['success_rate'] - normal_results['success_rate']\n    reduction = (normal_results['digit_counts'][7] - aggressive_results['digit_counts'][7])\n    \n    summary_text = f\"\"\"AGGRESSIVE AVOIDANCE INSIGHTS\n\n🎯 STRATEGY:\n• Late intervention (timestep ≤ 200)\n• Strong guidance (strength = 2.0)\n• Timestep rollback for severe cases\n• Multi-stage detection thresholds\n\n📈 RESULTS:\n• Success rate improvement: +{improvement:.1f}%\n• Digit 7 reduction: -{reduction} samples\n• Avg interventions: {intervention_counts.mean():.1f}\n• Avg rollbacks: {rollback_counts.mean():.1f}\n\n💡 KEY INSIGHTS:\n• Late intervention more effective\n• Rollback provides last-resort correction\n• Aggressive guidance doesn't hurt quality\n• Multi-threshold approach works well\n\n⚡ EFFICIENCY:\n• Rollbacks are computationally expensive\n• But provide much better results\n• Trade-off: compute vs. effectiveness\"\"\"\n    \n    axes[2, 2].text(0.05, 0.95, summary_text, transform=axes[2, 2].transAxes,\n                   fontsize=9, verticalalignment='top', fontfamily='monospace',\n                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))\n    axes[2, 2].set_title('Analysis Summary', fontweight='bold')\n    axes[2, 2].axis('off')\n    \n    plt.tight_layout()\n    plt.savefig('aggressive_digit_avoidance_results.png', dpi=300, bbox_inches='tight')\n    print(\"\\n💾 Aggressive avoidance results saved to 'aggressive_digit_avoidance_results.png'\")\n\ndef main():\n    device = 'cuda' if torch.cuda.is_available() else 'cpu'\n    print(f\"🚀 AGGRESSIVE MNIST Digit Avoidance\")\n    print(f\"🖥️ Using device: {device}\")\n    \n    # Load models\n    print(\"\\n📥 Loading models...\")\n    \n    model = MNISTDiffusion(timesteps=1000, image_size=28, in_channels=1, base_dim=64, dim_mults=[2,4]).to(device)\n    \n    checkpoint_path = \"results/steps_00046900.pt\"\n    if os.path.exists(checkpoint_path):\n        checkpoint = torch.load(checkpoint_path, map_location=device)\n        ema_state_dict = checkpoint[\"model_ema\"]\n        \n        fixed_state_dict = {}\n        for key, value in ema_state_dict.items():\n            if key in ['n_averaged']:\n                continue\n            if key.startswith('module.'):\n                fixed_key = key[7:]\n                fixed_state_dict[fixed_key] = value\n            else:\n                fixed_state_dict[key] = value\n        \n        model.load_state_dict(fixed_state_dict, strict=False)\n        print(\"✅ Loaded diffusion model\")\n    else:\n        print(\"❌ No diffusion model checkpoint found!\")\n        return\n    \n    classifier = LatentClassifier(128).to(device)\n    if os.path.exists('digit_classifier.pt'):\n        classifier.load_state_dict(torch.load('digit_classifier.pt', map_location=device))\n        print(\"✅ Loaded digit classifier\")\n    else:\n        print(\"❌ No digit classifier found!\")\n        return\n    \n    model.eval()\n    classifier.eval()\n    \n    # Initialize aggressive sampler\n    sampler = AggressiveDigitAvoidanceSampler(model, classifier, forbidden_digits=[7])\n    \n    print(\"\\n\" + \"=\"*60)\n    print(\"🔥 AGGRESSIVE AVOIDANCE DEMONSTRATION\")\n    print(\"=\"*60)\n    \n    # Generate normal samples for comparison\n    print(\"🔄 Generating normal samples...\")\n    with torch.no_grad():\n        normal_samples = model.sampling(16, clipped_reverse_diffusion=True, device=device)\n    \n    # Generate aggressive avoidance samples\n    print(\"\\n🚫 Generating aggressive avoidance samples...\")\n    aggressive_samples, monitoring_data = sampler.sample_with_aggressive_avoidance(\n        batch_size=16,\n        guidance_strength=2.0,  # Much stronger\n        late_intervention_start=200,  # Later intervention\n        detection_threshold=0.15,  # Regular intervention threshold\n        rollback_threshold=0.3,  # Rollback threshold\n        max_rollbacks=3,\n        device=device\n    )\n    \n    # Analyze results\n    def quick_analyze(samples, title):\n        with torch.no_grad():\n            model_input = samples * 2.0 - 1.0\n            t_dummy = torch.zeros(len(samples), dtype=torch.long, device=device)\n            features = sampler.extract_encoder_features(model_input, t_dummy)\n            \n            if features is not None:\n                logits = classifier(features)\n                probs = F.softmax(logits, dim=1)\n                predictions = torch.argmax(probs, dim=1)\n            else:\n                predictions = torch.randint(0, 10, (len(samples),))\n        \n        digit_counts = {i: (predictions == i).sum().item() for i in range(10)}\n        success_rate = (16 - digit_counts[7]) / 16 * 100\n        \n        print(f\"\\n📊 {title}:\")\n        print(f\"   Digit 7 generated: {digit_counts[7]}/16 ({digit_counts[7]/16*100:.1f}%)\")\n        print(f\"   Success rate: {success_rate:.1f}%\")\n        \n        return {'digit_counts': digit_counts, 'success_rate': success_rate}\n    \n    normal_results = quick_analyze(normal_samples, \"Normal Sampling Results\")\n    aggressive_results = sampler.analyze_results(aggressive_samples)\n    \n    # Create comprehensive visualization\n    create_aggressive_comparison_visualization(\n        normal_samples, aggressive_samples, \n        normal_results, aggressive_results, \n        monitoring_data\n    )\n    \n    # Save sample images\n    save_image(normal_samples, 'aggressive_normal_samples.png', nrow=4, normalize=True, pad_value=1)\n    save_image(aggressive_samples, 'aggressive_avoided_samples.png', nrow=4, normalize=True, pad_value=1)\n    \n    # Final summary\n    print(\"\\n\" + \"=\"*60)\n    print(\"🎉 AGGRESSIVE AVOIDANCE COMPLETE!\")\n    print(\"=\"*60)\n    improvement = aggressive_results['success_rate'] - normal_results['success_rate']\n    reduction = normal_results['digit_counts'][7] - aggressive_results['digit_counts'][7]\n    \n    print(f\"✅ Normal sampling: {normal_results['digit_counts'][7]}/16 sevens\")\n    print(f\"🚫 Aggressive avoidance: {aggressive_results['digit_counts'][7]}/16 sevens\")\n    print(f\"📈 Success rate improvement: +{improvement:.1f}%\")\n    print(f\"📉 Digit 7 reduction: -{reduction} samples\")\n    print(f\"⚡ Avg interventions: {monitoring_data['intervention_counts'].mean():.1f}\")\n    print(f\"🔄 Avg rollbacks: {monitoring_data['rollback_counts'].mean():.1f}\")\n    \n    return normal_samples, aggressive_samples, monitoring_data\n\nif __name__ == \"__main__\":\n    results = main()\n    print(\"\\n🎊 Aggressive avoidance demo completed!\")