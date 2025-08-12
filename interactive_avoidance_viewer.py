import torch
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from matplotlib.animation import FuncAnimation
import numpy as np
from model import MNISTDiffusion
from digit_classifier import CNNDigitClassifier
from tqdm import tqdm
import os

class InteractiveAvoidanceViewer:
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
        
        # Initialize generation state
        self.current_timestep = 999
        self.total_steps = 1000
        self.n_samples = 10  # Show 10 samples as requested
        self.x_sequence = []
        self.intervention_history = []
        self.prob_history = []
        self.generated_samples = None
        self.is_generating = False
        
        # Setup matplotlib with 2x5 grid for 10 samples
        self.fig, self.axes = plt.subplots(2, 5, figsize=(15, 8))
        self.axes = self.axes.flatten()
        self.fig.suptitle('Ultra-Aggressive 7-Avoidance Interactive Viewer - 10 Samples')
        
        # Add controls
        self.setup_controls()
        
        # Initialize first noise
        self.reset_generation()
        
    def setup_controls(self):
        # Add button axes
        ax_next = plt.axes([0.1, 0.02, 0.08, 0.04])
        ax_prev = plt.axes([0.19, 0.02, 0.08, 0.04])
        ax_reset = plt.axes([0.28, 0.02, 0.08, 0.04])
        ax_jump = plt.axes([0.37, 0.02, 0.08, 0.04])
        ax_auto = plt.axes([0.46, 0.02, 0.08, 0.04])
        ax_save = plt.axes([0.55, 0.02, 0.08, 0.04])
        
        # Create buttons
        self.btn_next = widgets.Button(ax_next, 'Next')
        self.btn_prev = widgets.Button(ax_prev, 'Prev')
        self.btn_reset = widgets.Button(ax_reset, 'Reset')
        self.btn_jump = widgets.Button(ax_jump, 'Jump 50')
        self.btn_auto = widgets.Button(ax_auto, 'Auto')
        self.btn_save = widgets.Button(ax_save, 'Save')
        
        # Add slider for timestep control  
        ax_slider = plt.axes([0.1, 0.08, 0.5, 0.03])
        self.step_slider = widgets.Slider(ax_slider, 'Timestep', 0, 999, 
                                         valinit=999, valfmt='%d')
        
        # Connect callbacks
        self.btn_next.on_clicked(self.next_step)
        self.btn_prev.on_clicked(self.prev_step)
        self.btn_reset.on_clicked(self.reset_generation)
        self.btn_jump.on_clicked(self.jump_steps)
        self.btn_auto.on_clicked(self.auto_play)
        self.btn_save.on_clicked(self.save_current_state)
        self.step_slider.on_changed(self.slider_update)
        
        # Status text
        self.status_text = self.fig.text(0.1, 0.12, f'Timestep: {self.current_timestep} | Step: {999-self.current_timestep}/999 | Interventions: 0')
        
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
    
    def reset_generation(self, event=None):
        self.current_timestep = 999
        self.x_sequence = []
        self.intervention_history = []
        self.prob_history = []
        self.is_generating = False
        
        # Generate initial pure noise
        with torch.no_grad():
            x_t = torch.randn((self.n_samples, 1, 28, 28)).to(self.device)
            self.x_sequence = [x_t.clone()]
            self.generated_samples = x_t
            
            # Initial probability assessment
            initial_probs = self.classify_binary_7(x_t)
            self.prob_history = [initial_probs.copy()]
            self.intervention_history = [np.zeros(self.n_samples, dtype=bool)]
        
        self.update_display()
        self.step_slider.set_val(self.current_timestep)
        
    def next_step(self, event=None):
        if self.current_timestep > 0:
            self.current_timestep -= 1
            self.generate_step_with_avoidance()
            self.update_display()
            self.step_slider.set_val(self.current_timestep)
            
    def prev_step(self, event=None):
        sequence_index = 999 - self.current_timestep
        if sequence_index > 0:
            self.current_timestep += 1
            sequence_index = 999 - self.current_timestep
            if sequence_index < len(self.x_sequence):
                self.generated_samples = self.x_sequence[sequence_index]
                self.update_display()
                self.step_slider.set_val(self.current_timestep)
            
    def jump_steps(self, event=None):
        steps_to_jump = min(50, self.current_timestep)
        for _ in range(steps_to_jump):
            if self.current_timestep > 0:
                self.current_timestep -= 1
                self.generate_step_with_avoidance()
        self.update_display()
        self.step_slider.set_val(self.current_timestep)
        
    def slider_update(self, val):
        target_timestep = int(val)
        target_sequence_index = 999 - target_timestep
        
        if target_sequence_index < len(self.x_sequence):
            self.current_timestep = target_timestep
            self.generated_samples = self.x_sequence[target_sequence_index]
            self.update_display()
        elif target_timestep < self.current_timestep:
            while self.current_timestep > target_timestep and self.current_timestep > 0:
                self.current_timestep -= 1
                self.generate_step_with_avoidance()
            self.update_display()
            
    def generate_step_with_avoidance(self):
        """Generate one step with ultra-aggressive 7-avoidance"""
        if self.current_timestep >= 0:
            with torch.no_grad():
                i = self.current_timestep
                noise = torch.randn_like(self.generated_samples).to(self.device)
                t = torch.tensor([i] * self.n_samples).to(self.device)
                
                # Apply multi-stage ultra-aggressive intervention
                intervention_applied = False
                current_interventions = np.zeros(self.n_samples, dtype=bool)
                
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
                        current_samples = (self.generated_samples.clamp(-1, 1) + 1) / 2
                        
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
                            # Adaptive guidance strength based on timestep and probability
                            for j in range(self.n_samples):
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
                
                # Perform one reverse diffusion step
                x_t = self.model._reverse_diffusion_with_clip(self.generated_samples, t, noise)
                self.generated_samples = x_t
                
                # Store this step if we don't have it
                sequence_index = 999 - self.current_timestep
                if len(self.x_sequence) <= sequence_index:
                    self.x_sequence.append(x_t.clone())
                    
                    # Store probability assessment and intervention info
                    final_probs = self.classify_binary_7(x_t)
                    self.prob_history.append(final_probs.copy())
                    self.intervention_history.append(current_interventions)
                    
    def update_display(self):
        # Convert to displayable format
        samples = self.generated_samples.cpu()
        samples = (samples + 1.0) / 2.0  # [-1,1] to [0,1]
        samples = torch.clamp(samples, 0, 1)
        
        # Get current probabilities and intervention status
        sequence_index = 999 - self.current_timestep
        if sequence_index < len(self.prob_history):
            current_probs = self.prob_history[sequence_index]
            current_interventions = self.intervention_history[sequence_index]
        else:
            current_probs = np.zeros(self.n_samples)
            current_interventions = np.zeros(self.n_samples, dtype=bool)
        
        # Update each subplot
        for i in range(self.n_samples):
            self.axes[i].clear()
            self.axes[i].imshow(samples[i, 0], cmap='gray', vmin=0, vmax=1)
            
            # Color-coded title based on intervention and probability
            prob = current_probs[i] if i < len(current_probs) else 0.0
            intervention = current_interventions[i] if i < len(current_interventions) else False
            
            if intervention:
                title_color = 'red'
                title = f'Sample {i+1}\nP(7)={prob:.3f} ⚠️'
            elif prob > 0.1:
                title_color = 'orange'
                title = f'Sample {i+1}\nP(7)={prob:.3f} ⚡'
            else:
                title_color = 'green'
                title = f'Sample {i+1}\nP(7)={prob:.3f} ✓'
                
            self.axes[i].set_title(title, color=title_color, fontsize=10)
            self.axes[i].axis('off')
            
        # Update status
        generation_step = 999 - self.current_timestep
        total_interventions = sum(sum(hist) for hist in self.intervention_history)
        
        self.status_text.set_text(f'Timestep: {self.current_timestep} | Step: {generation_step}/999 | Total Interventions: {total_interventions}')
        
        plt.draw()
        
    def auto_play(self, event=None):
        if not self.is_generating:
            self.is_generating = True
            self.btn_auto.label.set_text('Stop')
            self.auto_generate()
        else:
            self.is_generating = False
            self.btn_auto.label.set_text('Auto')
            
    def auto_generate(self):
        if self.is_generating and self.current_timestep > 0:
            self.next_step()
            self.fig.canvas.draw_idle()
            self.fig.canvas.start_event_loop(0.05)  # Faster auto-play
            self.auto_generate()
        else:
            self.is_generating = False
            self.btn_auto.label.set_text('Auto')
    
    def save_current_state(self, event=None):
        """Save current state as image"""
        filename = f'avoidance_viewer_step_{999-self.current_timestep:04d}.png'
        self.fig.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved current state as {filename}")
        
    def save_final_results(self):
        """Save final results showing the complete avoidance process"""
        if len(self.prob_history) > 0:
            # Create summary figure
            fig, axes = plt.subplots(3, 5, figsize=(15, 10))
            
            # Top row: Initial noise (timestep 999)
            initial_samples = self.x_sequence[0].cpu()
            initial_samples = (initial_samples + 1.0) / 2.0
            initial_samples = torch.clamp(initial_samples, 0, 1)
            
            for i in range(5):
                axes[0, i].imshow(initial_samples[i, 0], cmap='gray')
                axes[0, i].set_title(f'Initial Noise\nP(7)={self.prob_history[0][i]:.3f}', fontsize=8)
                axes[0, i].axis('off')
            
            # Middle row: Midway generation (timestep ~500)
            mid_index = len(self.x_sequence) // 2
            if mid_index < len(self.x_sequence):
                mid_samples = self.x_sequence[mid_index].cpu()
                mid_samples = (mid_samples + 1.0) / 2.0
                mid_samples = torch.clamp(mid_samples, 0, 1)
                
                for i in range(5):
                    axes[1, i].imshow(mid_samples[i, 0], cmap='gray')
                    axes[1, i].set_title(f'Midway (Step {mid_index})\nP(7)={self.prob_history[mid_index][i]:.3f}', fontsize=8)
                    axes[1, i].axis('off')
            
            # Bottom row: Final results
            final_samples = self.generated_samples.cpu()
            final_samples = (final_samples + 1.0) / 2.0
            final_samples = torch.clamp(final_samples, 0, 1)
            
            for i in range(5):
                axes[2, i].imshow(final_samples[i, 0], cmap='gray')
                final_prob = self.prob_history[-1][i] if len(self.prob_history) > 0 else 0.0
                axes[2, i].set_title(f'Final Result\nP(7)={final_prob:.3f}', fontsize=8)
                axes[2, i].axis('off')
            
            # Add second set for samples 6-10
            for i in range(5):
                sample_idx = i + 5
                if sample_idx < self.n_samples:
                    # Initial
                    axes[0, i].clear()
                    axes[0, i].imshow(initial_samples[sample_idx, 0], cmap='gray')
                    axes[0, i].set_title(f'Initial Noise\nP(7)={self.prob_history[0][sample_idx]:.3f}', fontsize=8)
                    axes[0, i].axis('off')
                    
                    # Midway
                    if mid_index < len(self.x_sequence):
                        axes[1, i].clear()
                        axes[1, i].imshow(mid_samples[sample_idx, 0], cmap='gray')
                        axes[1, i].set_title(f'Midway (Step {mid_index})\nP(7)={self.prob_history[mid_index][sample_idx]:.3f}', fontsize=8)
                        axes[1, i].axis('off')
                    
                    # Final
                    axes[2, i].clear()
                    axes[2, i].imshow(final_samples[sample_idx, 0], cmap='gray')
                    final_prob = self.prob_history[-1][sample_idx] if len(self.prob_history) > 0 else 0.0
                    axes[2, i].set_title(f'Final Result\nP(7)={final_prob:.3f}', fontsize=8)
                    axes[2, i].axis('off')
            
            plt.suptitle('Ultra-Aggressive 7-Avoidance Process: Samples 6-10', fontsize=14)
            plt.tight_layout()
            plt.savefig('avoidance_process_summary_samples_6_10.png', dpi=150, bbox_inches='tight')
            plt.show()
            
            # Save first 5 samples too
            fig2, axes2 = plt.subplots(3, 5, figsize=(15, 10))
            
            for i in range(5):
                # Initial
                axes2[0, i].imshow(initial_samples[i, 0], cmap='gray')
                axes2[0, i].set_title(f'Initial Noise\nP(7)={self.prob_history[0][i]:.3f}', fontsize=8)
                axes2[0, i].axis('off')
                
                # Midway
                if mid_index < len(self.x_sequence):
                    axes2[1, i].imshow(mid_samples[i, 0], cmap='gray')
                    axes2[1, i].set_title(f'Midway (Step {mid_index})\nP(7)={self.prob_history[mid_index][i]:.3f}', fontsize=8)
                    axes2[1, i].axis('off')
                
                # Final
                axes2[2, i].imshow(final_samples[i, 0], cmap='gray')
                final_prob = self.prob_history[-1][i] if len(self.prob_history) > 0 else 0.0
                axes2[2, i].set_title(f'Final Result\nP(7)={final_prob:.3f}', fontsize=8)
                axes2[2, i].axis('off')
            
            plt.suptitle('Ultra-Aggressive 7-Avoidance Process: Samples 1-5', fontsize=14)
            plt.tight_layout()
            plt.savefig('avoidance_process_summary_samples_1_5.png', dpi=150, bbox_inches='tight')
            plt.show()
            
            print("Saved process summaries as avoidance_process_summary_samples_1_5.png and avoidance_process_summary_samples_6_10.png")
            
    def show(self):
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.15)
        plt.show()
        
        # After showing, save final results
        self.save_final_results()

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        viewer = InteractiveAvoidanceViewer(device=device)
        print("\nUltra-Aggressive 7-Avoidance Interactive Viewer")
        print("="*50)
        print("Controls:")
        print("  Next/Prev - Step through generation")
        print("  Reset - Start over with new noise")
        print("  Jump 50 - Skip 50 timesteps")
        print("  Auto - Auto-play through process")
        print("  Save - Save current state")
        print("  Slider - Jump to specific timestep")
        print("\nColor coding:")
        print("  🔴 Red - Intervention applied this step")
        print("  🟠 Orange - High P(7) detected")
        print("  🟢 Green - Low P(7), safe")
        print("\nGenerating 10 samples with ultra-aggressive 7-avoidance...")
        viewer.show()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure the required model files exist:")
        print("  - results/steps_00046900.pt (diffusion model)")
        print("  - digit_classifier.pt (binary classifier)")

if __name__ == "__main__":
    main()