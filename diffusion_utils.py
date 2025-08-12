import torch
from model import MNISTDiffusion
from tqdm import tqdm

class DiffusionContinuer:
    """Utility class to continue reverse diffusion from any timestep with a given image"""
    
    def __init__(self, model_path, device="cpu"):
        """
        Initialize the diffusion continuer
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run inference on ("cpu" or "cuda")
        """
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
        else:
            self.model.load_state_dict(checkpoint)
            
        self.model.eval()
        self.model.to(device)
    
    def continue_reverse_diffusion(self, img, start_timestep, end_timestep=0, use_clipped=True, show_progress=True):
        """
        Continue reverse diffusion process from a given timestep with a given image
        
        Args:
            img: Input image tensor of shape (batch_size, channels, height, width) or (channels, height, width)
                 Should be in range [-1, 1] (diffusion model's expected input range)
            start_timestep: Timestep to start from (e.g., 500)
            end_timestep: Timestep to end at (default: 0 for fully denoised)
            use_clipped: Whether to use clipped reverse diffusion (recommended: True)
            show_progress: Whether to show progress bar
            
        Returns:
            final_img: Final denoised image(s) in range [0, 1]
            sequence: List of intermediate images if you want to see the process
        """
        # Handle single image input
        if len(img.shape) == 3:
            img = img.unsqueeze(0)  # Add batch dimension
            
        # Ensure image is on the correct device
        img = img.to(self.device)
        
        # Validate inputs
        assert start_timestep >= end_timestep >= 0, "start_timestep must be >= end_timestep >= 0"
        assert start_timestep < 1000, "start_timestep must be < 1000"
        
        x_t = img.clone()
        sequence = [x_t.clone()]
        
        # Progress bar setup
        timestep_range = range(start_timestep, end_timestep - 1, -1)
        if show_progress:
            timestep_range = tqdm(timestep_range, desc=f"Diffusion {start_timestep}→{end_timestep}")
        
        with torch.no_grad():
            for t in timestep_range:
                # Generate random noise for this step
                noise = torch.randn_like(x_t).to(self.device)
                
                # Create timestep tensor
                t_tensor = torch.tensor([t] * x_t.shape[0]).to(self.device)
                
                # Perform one reverse diffusion step
                if use_clipped:
                    x_t = self.model._reverse_diffusion_with_clip(x_t, t_tensor, noise)
                else:
                    x_t = self.model._reverse_diffusion(x_t, t_tensor, noise)
                
                # Store intermediate result
                sequence.append(x_t.clone())
        
        # Convert final result to [0, 1] range for display/saving
        final_img = (x_t + 1.0) / 2.0
        final_img = torch.clamp(final_img, 0, 1)
        
        return final_img, sequence
    
    def add_noise_to_image(self, img, target_timestep):
        """
        Add noise to a clean image to simulate forward diffusion to a specific timestep
        
        Args:
            img: Clean image tensor in range [0, 1]
            target_timestep: Timestep to noise the image to (0=clean, 999=pure noise)
            
        Returns:
            noisy_img: Noised image in range [-1, 1] ready for reverse diffusion
        """
        # Handle single image input
        if len(img.shape) == 3:
            img = img.unsqueeze(0)
            
        # Convert [0, 1] to [-1, 1] range
        img = (img * 2.0) - 1.0
        img = img.to(self.device)
        
        # Generate noise
        noise = torch.randn_like(img).to(self.device)
        
        # Create timestep tensor
        t_tensor = torch.tensor([target_timestep] * img.shape[0]).to(self.device)
        
        with torch.no_grad():
            # Apply forward diffusion
            noisy_img = self.model._forward_diffusion(img, t_tensor, noise)
            
        return noisy_img
    
    def denoise_image(self, noisy_img, estimated_timestep, steps=None):
        """
        Convenience method to fully denoise an image from an estimated timestep
        
        Args:
            noisy_img: Noisy image tensor
            estimated_timestep: Estimated current noise level (0-999)
            steps: Number of denoising steps (default: go to timestep 0)
            
        Returns:
            clean_img: Denoised image in range [0, 1]
        """
        if steps is None:
            end_timestep = 0
        else:
            end_timestep = max(0, estimated_timestep - steps)
            
        clean_img, _ = self.continue_reverse_diffusion(
            noisy_img, 
            start_timestep=estimated_timestep,
            end_timestep=end_timestep
        )
        
        return clean_img

# Example usage functions
def load_continuer(model_path="results/steps_00046900.pt", device="cpu"):
    """Convenience function to load a diffusion continuer"""
    return DiffusionContinuer(model_path, device)

def continue_from_timestep(img, timestep, model_path="results/steps_00046900.pt", device="cpu"):
    """
    Simple function to continue diffusion from a specific timestep
    
    Args:
        img: Image tensor in range [-1, 1]
        timestep: Starting timestep
        model_path: Path to model checkpoint
        device: Device to use
        
    Returns:
        clean_img: Final denoised image in range [0, 1]
    """
    continuer = DiffusionContinuer(model_path, device)
    final_img, _ = continuer.continue_reverse_diffusion(img, timestep)
    return final_img

if __name__ == "__main__":
    # Example usage
    print("Diffusion Continuer - Example Usage")
    
    # Load the continuer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    continuer = load_continuer(device=device)
    
    # Example 1: Start with random noise at timestep 500 and denoise to 0
    print("\nExample 1: Denoise from timestep 500")
    noise = torch.randn(1, 1, 28, 28)  # Random noise
    final_img, sequence = continuer.continue_reverse_diffusion(
        noise, start_timestep=500, end_timestep=0
    )
    print(f"Generated image shape: {final_img.shape}")
    print(f"Sequence length: {len(sequence)} steps")
    
    # Example 2: Take a clean image, add noise, then denoise part way
    print("\nExample 2: Add noise then partially denoise")
    clean_img = torch.rand(1, 1, 28, 28)  # Fake clean image
    noisy_img = continuer.add_noise_to_image(clean_img, target_timestep=300)
    partially_clean = continuer.continue_reverse_diffusion(
        noisy_img, start_timestep=300, end_timestep=100
    )[0]
    print(f"Partially denoised image shape: {partially_clean.shape}")
    
    # Example 3: Simple denoising
    print("\nExample 3: Simple denoising")
    very_noisy = torch.randn(1, 1, 28, 28) * 2 - 1  # Very noisy image in [-1, 1]
    clean_result = continuer.denoise_image(very_noisy, estimated_timestep=800)
    print(f"Clean result shape: {clean_result.shape}")
    
    print("\nDone! Use DiffusionContinuer class for your own applications.")