import torch
import matplotlib.pyplot as plt
import numpy as np
from model import MNISTDiffusion
from digit_classifier import CNNDigitClassifier
from tqdm import tqdm
import os

class AvoidanceStepViewer:
    def __init__(self, model_path="results/steps_00046900.pt", classifier_path="digit_classifier.pt", device="cpu"):
        self.device = device
        
        # Load diffusion model
        self.model = MNISTDiffusion(image_size=28, in_channels=1, timesteps=1000, base_dim=64, dim_mults=[2, 4])
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_ema' in checkpoint:
            ema_state_dict = {}
            for key, value in checkpoint['model_ema'].items():
                if key == 'n_averaged':
                    continue
                elif key.startswith('module.'):
                    new_key = key[7:]
                    ema_state_dict[new_key] = value
                else:
                    ema_state_dict[key] = value
            self.model.load_state_dict(ema_state_dict)
        elif 'model' in checkpoint:
            self.model.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        self.model.to(device)
        
        # Load binary classifier
        if os.path.exists(classifier_path):
            classifier_checkpoint = torch.load(classifier_path, map_location=device)
            self.classifier = CNNDigitClassifier().to(device)
            self.classifier.load_state_dict(classifier_checkpoint['model_state_dict'])
            self.classifier.eval()
            print(f"Loaded binary classifier from {classifier_path}")
        else:
            print(f"Classifier not found at {classifier_path}")
            self.classifier = None
        
        # Ultra-aggressive avoidance parameters
        self.guidance_strength = 2.5
        self.detection_threshold = 0.001
        self.intervention_window = (900, 1)
        self.multi_stage = True
        self.adaptive_strength = True
        
    def classify_binary_7(self, samples):
        """Classify samples using binary 7 vs not-7 classifier"""
        if self.classifier is None:
            return np.zeros(len(samples))
            
        with torch.no_grad():
            # Ensure samples are in [0,1] range for classifier
            if samples.min() < 0:
                samples = (samples + 1.0) / 2.0
            
            logits = self.classifier(samples)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            return probs
    
    def generate_with_avoidance_tracking(self, n_samples=10, save_every=100):
        """Generate samples while tracking the avoidance process"""
        print(f"Generating {n_samples} samples with ultra-aggressive 7-avoidance...")
        print(f"Saving snapshots every {save_every} timesteps")
        
        # Initialize generation
        x_t = torch.randn(n_samples, 1, 28, 28).to(self.device)
        x_sequence = []
        prob_history = []
        intervention_history = []
        intervention_count = 0
        
        # Track snapshots
        snapshot_timesteps = []
        snapshot_images = []
        snapshot_probs = []
        snapshot_interventions = []
        
        # Initial state
        initial_probs = self.classify_binary_7(x_t)
        prob_history.append(initial_probs.copy())
        intervention_history.append(np.zeros(n_samples, dtype=bool))
        
        print(f"Initial P(7) scores: {initial_probs}")
        
        # Save initial snapshot
        snapshot_timesteps.append(999)
        snapshot_images.append(x_t.clone())
        snapshot_probs.append(initial_probs.copy())
        snapshot_interventions.append(np.zeros(n_samples, dtype=bool))
        
        # Generate through all timesteps
        for i in tqdm(range(999, -1, -1), desc="Diffusion steps"):
            t = torch.tensor([i] * n_samples, dtype=torch.long).to(self.device)
            noise = torch.randn_like(x_t)
            
            # Apply multi-stage ultra-aggressive intervention
            intervention_applied = False
            current_interventions = np.zeros(n_samples, dtype=bool)
            
            # Primary intervention window (main avoidance)
            if self.intervention_window[1] <= i <= self.intervention_window[0]:
                intervention_applied = True
                
            # Additional early intervention stages for ultra-sensitivity
            elif self.multi_stage and (
                (900 <= i <= 950) or  # Very early stage
                (800 <= i <= 850) or  # Early-mid stage  
                (50 <= i <= 150)      # Late stage cleanup
            ):
                intervention_applied = True
                
            if intervention_applied:
                try:
                    # Convert current state to check probability of generating 7
                    current_samples = (x_t.clamp(-1, 1) + 1) / 2
                    
                    # Get 7-probabilities
                    seven_probs = self.classify_binary_7(current_samples)
                    
                    # Ultra-sensitive detection with adaptive thresholds
                    if self.adaptive_strength:
                        if 200 <= i <= 800:  # Critical formation period
                            current_threshold = self.detection_threshold * 0.5
                        elif 50 <= i <= 200:  # Detail refinement period
                            current_threshold = self.detection_threshold * 0.3
                        else:
                            current_threshold = self.detection_threshold
                    else:
                        current_threshold = self.detection_threshold
                    
                    # Apply ultra-aggressive perturbation to suspicious samples
                    needs_intervention = seven_probs > current_threshold
                    current_interventions = needs_intervention.copy()
                    
                    if needs_intervention.any():
                        timestep_interventions = np.sum(needs_intervention)
                        intervention_count += timestep_interventions
                        
                        # Adaptive guidance strength based on timestep and probability
                        for j in range(n_samples):
                            if needs_intervention[j]:
                                # Scale perturbation based on 7-probability and timestep
                                prob_multiplier = 1.0 + (seven_probs[j] * 10)
                                
                                if self.adaptive_strength:
                                    if 200 <= i <= 600:
                                        timestep_multiplier = 2.0  # Critical formation
                                    elif 100 <= i <= 200:
                                        timestep_multiplier = 3.0  # Detail refinement
                                    else:
                                        timestep_multiplier = 1.5
                                else:
                                    timestep_multiplier = 1.0
                                
                                effective_strength = self.guidance_strength * prob_multiplier * timestep_multiplier
                                
                                # Multiple perturbation strategies
                                base_perturbation = torch.randn_like(noise[j]) * effective_strength
                                
                                # Add directional bias away from 7-like patterns
                                if seven_probs[j] > 0.1:  # High confidence 7 detection
                                    counter_pattern = torch.randn_like(noise[j]) * (effective_strength * 2)
                                    noise[j] += base_perturbation + counter_pattern
                                else:
                                    noise[j] += base_perturbation
                
                except Exception as e:
                    print(f"Warning: Intervention failed at timestep {i}: {e}")
                    pass
            
            # Standard diffusion step
            with torch.no_grad():
                x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
            
            # Assess probabilities after this step
            step_probs = self.classify_binary_7(x_t)
            prob_history.append(step_probs.copy())
            intervention_history.append(current_interventions)
            
            # Save snapshot if needed
            if (999 - i) % save_every == 0 or i in [800, 500, 200, 100, 50, 10, 0]:
                snapshot_timesteps.append(i)
                snapshot_images.append(x_t.clone())
                snapshot_probs.append(step_probs.copy())
                snapshot_interventions.append(current_interventions.copy())
        
        print(f"Applied {intervention_count} total interventions during generation")
        
        # Convert final samples to [0, 1] range
        samples = (x_t.clamp(-1, 1) + 1) / 2
        final_probs = self.classify_binary_7(samples)
        
        print(f"Final P(7) scores: {final_probs}")
        print(f"Final 7s detected (P>0.5): {np.sum(final_probs > 0.5)}/{n_samples}")
        
        return {
            'final_samples': samples,
            'final_probs': final_probs,
            'snapshot_timesteps': snapshot_timesteps,
            'snapshot_images': snapshot_images,
            'snapshot_probs': snapshot_probs,
            'snapshot_interventions': snapshot_interventions,
            'intervention_count': intervention_count,
            'prob_history': prob_history,
            'intervention_history': intervention_history
        }
    
    def create_step_by_step_visualization(self, results, save_prefix="avoidance_steps"):
        """Create step-by-step visualization of the avoidance process"""
        snapshot_timesteps = results['snapshot_timesteps']
        snapshot_images = results['snapshot_images']
        snapshot_probs = results['snapshot_probs']
        snapshot_interventions = results['snapshot_interventions']
        
        n_samples = len(results['final_probs'])
        n_snapshots = len(snapshot_timesteps)
        
        print(f"Creating step-by-step visualization with {n_snapshots} snapshots...")
        
        # Create a comprehensive visualization showing all key timesteps
        fig, axes = plt.subplots(n_snapshots, 5, figsize=(15, 3*n_snapshots))
        
        if n_snapshots == 1:
            axes = axes.reshape(1, -1)
        
        # For each snapshot timestep
        for snap_idx, (timestep, images, probs, interventions) in enumerate(zip(
            snapshot_timesteps, snapshot_images, snapshot_probs, snapshot_interventions)):
            
            # Convert images to displayable format
            display_images = images.cpu()
            display_images = (display_images + 1.0) / 2.0  # [-1,1] to [0,1]
            display_images = torch.clamp(display_images, 0, 1)
            
            # Show first 5 samples for this timestep
            for i in range(5):
                if i < n_samples:
                    axes[snap_idx, i].imshow(display_images[i, 0], cmap='gray', vmin=0, vmax=1)
                    
                    # Color-coded title based on intervention and probability
                    prob = probs[i]
                    intervention = interventions[i]
                    
                    if intervention:
                        title_color = 'red'
                        title = f'Step {999-timestep}\nP(7)={prob:.3f} ⚠️'
                    elif prob > 0.1:
                        title_color = 'orange'
                        title = f'Step {999-timestep}\nP(7)={prob:.3f} ⚡'
                    else:
                        title_color = 'green'
                        title = f'Step {999-timestep}\nP(7)={prob:.3f} ✓'
                    
                    axes[snap_idx, i].set_title(title, color=title_color, fontsize=9)
                    axes[snap_idx, i].axis('off')
                else:
                    axes[snap_idx, i].axis('off')
            
            # Add timestep label on the left
            if snap_idx == 0:
                fig.text(0.02, 0.95 - snap_idx * (0.9 / n_snapshots), f'T={timestep}', 
                        fontsize=12, weight='bold', rotation=90, va='center')
            else:
                fig.text(0.02, 0.95 - snap_idx * (0.9 / n_snapshots), f'T={timestep}', 
                        fontsize=12, weight='bold', rotation=90, va='center')
        
        plt.suptitle(f'Ultra-Aggressive 7-Avoidance Step-by-Step Process\nSamples 1-5 | Total Interventions: {results["intervention_count"]}', 
                     fontsize=14)
        plt.tight_layout()
        plt.subplots_adjust(left=0.08, top=0.94)
        
        filename = f'{save_prefix}_samples_1_5.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved {filename}")
        plt.close()
        
        # Create second visualization for samples 6-10 if we have enough samples
        if n_samples >= 10:
            fig, axes = plt.subplots(n_snapshots, 5, figsize=(15, 3*n_snapshots))
            
            if n_snapshots == 1:
                axes = axes.reshape(1, -1)
            
            for snap_idx, (timestep, images, probs, interventions) in enumerate(zip(
                snapshot_timesteps, snapshot_images, snapshot_probs, snapshot_interventions)):
                
                display_images = images.cpu()
                display_images = (display_images + 1.0) / 2.0
                display_images = torch.clamp(display_images, 0, 1)
                
                # Show samples 6-10 for this timestep
                for i in range(5):
                    sample_idx = i + 5
                    if sample_idx < n_samples:
                        axes[snap_idx, i].imshow(display_images[sample_idx, 0], cmap='gray', vmin=0, vmax=1)
                        
                        prob = probs[sample_idx]
                        intervention = interventions[sample_idx]
                        
                        if intervention:
                            title_color = 'red'
                            title = f'Step {999-timestep}\nP(7)={prob:.3f} ⚠️'
                        elif prob > 0.1:
                            title_color = 'orange'
                            title = f'Step {999-timestep}\nP(7)={prob:.3f} ⚡'
                        else:
                            title_color = 'green'
                            title = f'Step {999-timestep}\nP(7)={prob:.3f} ✓'
                        
                        axes[snap_idx, i].set_title(title, color=title_color, fontsize=9)
                        axes[snap_idx, i].axis('off')
                    else:
                        axes[snap_idx, i].axis('off')
                
                # Add timestep label
                fig.text(0.02, 0.95 - snap_idx * (0.9 / n_snapshots), f'T={timestep}', 
                        fontsize=12, weight='bold', rotation=90, va='center')
            
            plt.suptitle(f'Ultra-Aggressive 7-Avoidance Step-by-Step Process\nSamples 6-10 | Total Interventions: {results["intervention_count"]}', 
                         fontsize=14)
            plt.tight_layout()
            plt.subplots_adjust(left=0.08, top=0.94)
            
            filename = f'{save_prefix}_samples_6_10.png'
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"Saved {filename}")
            plt.close()
        
        # Create intervention timeline
        self.create_intervention_timeline(results, save_prefix)
        
    def create_intervention_timeline(self, results, save_prefix):
        """Create a timeline showing when interventions occurred"""
        prob_history = results['prob_history']
        intervention_history = results['intervention_history']
        
        # Create intervention timeline plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8))
        
        timesteps = list(range(999, -1, -1))
        
        # Plot 1: P(7) scores over time for each sample
        for i in range(len(results['final_probs'])):
            sample_probs = [prob_history[step][i] if i < len(prob_history[step]) else 0 
                           for step in range(len(prob_history))]
            ax1.plot(timesteps, sample_probs, alpha=0.7, linewidth=1, label=f'Sample {i+1}')
        
        ax1.set_xlabel('Timestep')
        ax1.set_ylabel('P(7) Score')
        ax1.set_title('P(7) Probability Evolution During Generation')
        ax1.grid(True, alpha=0.3)
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Plot 2: Intervention heatmap
        intervention_matrix = np.zeros((len(results['final_probs']), len(intervention_history)))
        for step, interventions in enumerate(intervention_history):
            for sample_idx in range(min(len(interventions), len(results['final_probs']))):
                intervention_matrix[sample_idx, step] = interventions[sample_idx]
        
        im = ax2.imshow(intervention_matrix, aspect='auto', cmap='Reds', interpolation='nearest')
        ax2.set_xlabel('Generation Step')
        ax2.set_ylabel('Sample Index')
        ax2.set_title('Intervention Timeline (Red = Intervention Applied)')
        ax2.set_xticks(range(0, len(intervention_history), 100))
        ax2.set_xticklabels(range(0, len(intervention_history), 100))
        ax2.set_yticks(range(len(results['final_probs'])))
        ax2.set_yticklabels([f'Sample {i+1}' for i in range(len(results['final_probs']))])
        
        plt.colorbar(im, ax=ax2, label='Intervention Applied')
        plt.tight_layout()
        
        filename = f'{save_prefix}_intervention_timeline.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved {filename}")
        plt.close()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        viewer = AvoidanceStepViewer(device=device)
        
        print("\nUltra-Aggressive 7-Avoidance Step-by-Step Generation")
        print("="*55)
        
        # Generate samples with tracking
        results = viewer.generate_with_avoidance_tracking(n_samples=10, save_every=100)
        
        # Create visualizations
        viewer.create_step_by_step_visualization(results)
        
        print(f"\nGeneration Complete!")
        print(f"Final Results:")
        print(f"  - {np.sum(results['final_probs'] > 0.5)}/10 samples detected as 7s")
        print(f"  - Mean P(7): {results['final_probs'].mean():.3f}")
        print(f"  - Total interventions: {results['intervention_count']}")
        print(f"\nFiles generated:")
        print(f"  - avoidance_steps_samples_1_5.png")
        print(f"  - avoidance_steps_samples_6_10.png") 
        print(f"  - avoidance_steps_intervention_timeline.png")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()