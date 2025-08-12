import torch
import matplotlib.pyplot as plt
import matplotlib.widgets as widgets
from matplotlib.animation import FuncAnimation
import numpy as np
from model import MNISTDiffusion
from tqdm import tqdm

class InteractiveDiffusionViewer:
    def __init__(self, model_path, device="cpu"):
        self.device = device
        self.model = MNISTDiffusion(image_size=28, in_channels=1, timesteps=1000, base_dim=64, dim_mults=[2, 4])
        
        # Load trained model
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_ema' in checkpoint:
            # Use EMA model if available (better quality)
            # Remove 'module.' prefix from EMA model keys and filter out EMA-specific keys
            ema_state_dict = {}
            for key, value in checkpoint['model_ema'].items():
                if key == 'n_averaged':  # Skip EMA-specific key
                    continue
                elif key.startswith('module.'):
                    new_key = key[7:]  # Remove 'module.' prefix
                    ema_state_dict[new_key] = value
                else:
                    ema_state_dict[key] = value
            self.model.load_state_dict(ema_state_dict)
        elif 'model' in checkpoint:
            self.model.load_state_dict(checkpoint['model'])
        elif 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model.eval()
        self.model.to(device)
        
        # Initialize generation state
        self.current_timestep = 999  # Start at timestep 999 (pure noise)
        self.total_steps = 1000
        self.n_samples = 4
        self.x_sequence = []
        self.generated_samples = None
        self.is_generating = False
        
        # Setup matplotlib
        self.fig, self.axes = plt.subplots(2, 2, figsize=(10, 10))
        self.axes = self.axes.flatten()
        self.fig.suptitle('Interactive Diffusion Generation - Click to Step Through')
        
        # Add controls
        self.setup_controls()
        
        # Initialize first noise
        self.reset_generation()
        
    def setup_controls(self):
        # Add button axes
        ax_next = plt.axes([0.1, 0.02, 0.1, 0.04])
        ax_prev = plt.axes([0.21, 0.02, 0.1, 0.04])
        ax_reset = plt.axes([0.32, 0.02, 0.1, 0.04])
        ax_jump = plt.axes([0.43, 0.02, 0.1, 0.04])
        ax_auto = plt.axes([0.54, 0.02, 0.1, 0.04])
        
        # Create buttons
        self.btn_next = widgets.Button(ax_next, 'Next Step')
        self.btn_prev = widgets.Button(ax_prev, 'Prev Step')
        self.btn_reset = widgets.Button(ax_reset, 'Reset')
        self.btn_jump = widgets.Button(ax_jump, 'Jump 50')
        self.btn_auto = widgets.Button(ax_auto, 'Auto Play')
        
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
        self.step_slider.on_changed(self.slider_update)
        
        # Status text
        self.status_text = self.fig.text(0.7, 0.02, f'Timestep: {self.current_timestep} | Generation Step: {999-self.current_timestep}/999')
        
    def reset_generation(self, event=None):
        self.current_timestep = 999  # Start from pure noise (timestep 999)
        self.x_sequence = []
        self.is_generating = False
        
        # Generate initial pure noise
        with torch.no_grad():
            x_t = torch.randn((self.n_samples, 1, 28, 28)).to(self.device)
            self.x_sequence = [x_t.clone()]
            self.generated_samples = x_t
        
        self.update_display()
        self.step_slider.set_val(self.current_timestep)
        
    def next_step(self, event=None):
        if self.current_timestep > 0:
            self.current_timestep -= 1
            self.generate_step()
            self.update_display()
            self.step_slider.set_val(self.current_timestep)
            
    def prev_step(self, event=None):
        # Go back in the sequence (increase timestep, go to earlier generation step)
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
                self.generate_step()
        self.update_display()
        self.step_slider.set_val(self.current_timestep)
        
    def slider_update(self, val):
        target_timestep = int(val)
        target_sequence_index = 999 - target_timestep
        
        if target_sequence_index < len(self.x_sequence):
            # Go to existing step
            self.current_timestep = target_timestep
            self.generated_samples = self.x_sequence[target_sequence_index]
            self.update_display()
        elif target_timestep < self.current_timestep:
            # Need to generate forward steps (decrease timestep)
            while self.current_timestep > target_timestep and self.current_timestep > 0:
                self.current_timestep -= 1
                self.generate_step()
            self.update_display()
            
    def generate_step(self):
        if self.current_timestep >= 0:
            with torch.no_grad():
                noise = torch.randn_like(self.generated_samples).to(self.device)
                t = torch.tensor([self.current_timestep] * self.n_samples).to(self.device)
                
                # Perform one reverse diffusion step
                x_t = self.model._reverse_diffusion_with_clip(self.generated_samples, t, noise)
                self.generated_samples = x_t
                
                # Store this step if we don't have it
                sequence_index = 999 - self.current_timestep
                if len(self.x_sequence) <= sequence_index:
                    self.x_sequence.append(x_t.clone())
                    
    def update_display(self):
        # Convert to displayable format
        samples = self.generated_samples.cpu()
        samples = (samples + 1.0) / 2.0  # [-1,1] to [0,1]
        samples = torch.clamp(samples, 0, 1)
        
        # Update each subplot
        for i in range(self.n_samples):
            self.axes[i].clear()
            self.axes[i].imshow(samples[i, 0], cmap='gray', vmin=0, vmax=1)
            self.axes[i].set_title(f'Sample {i+1}')
            self.axes[i].axis('off')
            
        # Update status
        generation_step = 999 - self.current_timestep
        self.status_text.set_text(f'Timestep: {self.current_timestep} | Generation Step: {generation_step}/999')
        
        plt.draw()
        
    def auto_play(self, event=None):
        if not self.is_generating:
            self.is_generating = True
            self.btn_auto.label.set_text('Stop')
            self.auto_generate()
        else:
            self.is_generating = False
            self.btn_auto.label.set_text('Auto Play')
            
    def auto_generate(self):
        if self.is_generating and self.current_timestep > 0:
            self.next_step()
            # Schedule next step
            self.fig.canvas.draw_idle()
            self.fig.canvas.start_event_loop(0.1)  # Small delay
            self.auto_generate()
        else:
            self.is_generating = False
            self.btn_auto.label.set_text('Auto Play')
            
    def show(self):
        plt.tight_layout()
        plt.subplots_adjust(bottom=0.15)
        plt.show()

def main():
    # You'll need to specify your model path here
    model_path = "mnist_diffusion_model.pth"  # Update this path
    
    try:
        viewer = InteractiveDiffusionViewer(model_path, device="cpu")
        viewer.show()
    except FileNotFoundError:
        print(f"Model file not found: {model_path}")
        print("Please make sure you have a trained model file.")
        print("You can train a model using train_mnist.py first.")

if __name__ == "__main__":
    main()
