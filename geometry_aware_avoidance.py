import torch
import torch.nn.functional as F
import numpy as np
from model import MNISTDiffusion
from digit_classifier import CNNDigitClassifier
from tqdm import tqdm

class GeometryAwareDigitAvoidance:
    """
    Geometry-aware digit avoidance using natural gradients in the U-Net's learned metric.
    
    This implements the algorithm:
    1. Compute x0_pred from current xt at timestep t
    2. Get classifier score S(xt) = logit_7(C(x0_pred(xt, t)))
    3. Compute gradient g = ∇_xt S(xt)
    4. Use local SVD J = UΣV^T of bottleneck map f: xt ↦ h
    5. Form natural gradient: δx = -V_r Σ_r^-2 V_r^T g
    6. Update: xt ← xt + α δx
    """
    
    def __init__(self, diffusion_model_path, classifier_path, device="cpu", target_digit=7):
        """
        Initialize the geometry-aware avoidance system
        
        Args:
            diffusion_model_path: Path to trained diffusion model
            classifier_path: Path to trained digit classifier  
            device: Device to run on
            target_digit: Digit to avoid (default: 7)
        """
        self.device = device
        self.target_digit = target_digit
        
        # Load diffusion model
        self.diffusion_model = self._load_diffusion_model(diffusion_model_path)
        
        # Load classifier
        self.classifier = self._load_classifier(classifier_path)
        
        # Enable gradients for the diffusion model
        for param in self.diffusion_model.parameters():
            param.requires_grad_(True)
            
    def _load_diffusion_model(self, model_path):
        """Load the trained diffusion model"""
        model = MNISTDiffusion(image_size=28, in_channels=1, timesteps=1000, base_dim=64, dim_mults=[2, 4])
        checkpoint = torch.load(model_path, map_location=self.device)
        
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
            
        model = model.to(self.device)
        model.eval()
        return model
        
    def _load_classifier(self, classifier_path):
        """Load the trained digit classifier"""
        checkpoint = torch.load(classifier_path, map_location=self.device)
        classifier = CNNDigitClassifier()
        classifier.load_state_dict(checkpoint['model_state_dict'])
        classifier = classifier.to(self.device)
        classifier.eval()
        return classifier
    
    def compute_x0_pred(self, xt, t):
        """
        Compute x0 prediction from xt at timestep t
        
        Args:
            xt: Current noisy image
            t: Timestep tensor
            
        Returns:
            x0_pred: Predicted clean image
        """
        with torch.enable_grad():
            # Get noise prediction from U-Net
            pred_noise = self.diffusion_model.model(xt, t)
            
            # Compute alpha values
            alpha_t_cumprod = self.diffusion_model.alphas_cumprod.gather(-1, t).reshape(xt.shape[0], 1, 1, 1)
            
            # Predict x0: x0 = (xt - sqrt(1-α_t) * pred_noise) / sqrt(α_t)
            x0_pred = (xt - torch.sqrt(1. - alpha_t_cumprod) * pred_noise) / torch.sqrt(alpha_t_cumprod)
            
            # Clamp to [-1, 1] range
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
            
            return x0_pred
    
    def compute_classifier_score(self, xt, t):
        """
        Compute classifier score S(xt) = logit_target(C(x0_pred(xt, t)))
        
        Args:
            xt: Current noisy image
            t: Timestep tensor
            
        Returns:
            score: Classifier logit for target digit
        """
        # Compute x0 prediction
        x0_pred = self.compute_x0_pred(xt, t)
        
        # Convert from [-1, 1] to [0, 1] for classifier
        x0_for_classifier = (x0_pred + 1.0) / 2.0
        
        # Get classifier logit
        logit = self.classifier(x0_for_classifier)
        
        # Return the logit - if it's 2D, keep all dimensions for gradients
        if len(logit.shape) > 1:
            return logit.squeeze(-1)  # Only squeeze last dimension if it's size 1
        return logit
    
    def compute_score_gradient(self, xt, t):
        """
        Compute gradient g = ∇_xt S(xt)
        
        Args:
            xt: Current noisy image (requires_grad=True)
            t: Timestep tensor
            
        Returns:
            gradient: Gradient of classifier score w.r.t. xt
        """
        # Ensure xt requires gradients
        if not xt.requires_grad:
            xt = xt.requires_grad_(True)
            
        # Compute classifier score
        score = self.compute_classifier_score(xt, t)
        
        # Compute gradient
        gradient = torch.autograd.grad(
            outputs=score.sum(),  # Sum over batch if needed
            inputs=xt,
            create_graph=False,
            retain_graph=False
        )[0]
        
        return gradient
    
    def compute_simplified_metric_gradient(self, xt, t, gradient):
        """
        Simplified version: Use spatial-based weighting instead of full SVD
        
        Args:
            xt: Input tensor
            t: Timestep tensor
            gradient: Standard gradient
            
        Returns:
            weighted_gradient: Spatially-weighted gradient
        """
        # Simple spatial weighting based on gradient magnitude
        with torch.no_grad():
            # Use spatial variance of the gradient itself for weighting
            grad_magnitude = torch.abs(gradient)
            spatial_importance = torch.mean(grad_magnitude, dim=1, keepdim=True)  # Average across channels
            spatial_importance = spatial_importance / (torch.mean(spatial_importance, dim=[2, 3], keepdim=True) + 1e-8)
            
            # Apply smooth weighting
            weight_factor = 0.5 + 0.5 * spatial_importance  # Between 0.5 and 1.0
        
        # Apply weighting to gradient
        weighted_gradient = gradient * weight_factor
        
        return weighted_gradient
    
    def compute_natural_gradient(self, xt, t, gradient, rank=None):
        """
        Simplified natural gradient using feature weighting
        
        Args:
            xt: Current noisy image
            t: Timestep tensor
            gradient: Gradient g = ∇_xt S(xt)
            rank: Not used in simplified version
            
        Returns:
            natural_grad: Feature-weighted gradient direction
        """
        # Use simplified metric gradient instead of full SVD
        natural_grad = self.compute_simplified_metric_gradient(xt, t, gradient)
        
        return -natural_grad  # Negative for avoidance
    
    def normalize_direction(self, direction, norm_type='l2'):
        """
        Normalize the update direction
        
        Args:
            direction: Update direction tensor
            norm_type: Type of normalization ('l2', 'g_norm')
            
        Returns:
            normalized_direction: Normalized direction
        """
        if norm_type == 'l2':
            # Simple L2 normalization
            norm = torch.norm(direction.flatten(1), dim=1, keepdim=True)
            norm = norm.view(-1, 1, 1, 1)
            normalized = direction / (norm + 1e-8)
        elif norm_type == 'g_norm':
            # Could implement G-norm here if needed
            # For now, fall back to L2
            normalized = self.normalize_direction(direction, 'l2')
        else:
            normalized = direction
            
        return normalized
    
    def apply_guided_avoidance_step(self, xt, t, alpha=0.01, target_digits=None, guidance_strength=0.5, rank=None, norm_type='l2'):
        """
        Apply one step of geometry-aware digit avoidance with positive guidance toward specific digits
        
        Args:
            xt: Current noisy image
            t: Timestep tensor
            alpha: Step size for avoidance update
            target_digits: List of digits to guide toward (e.g., [0, 1, 3, 8])
            guidance_strength: Strength of positive guidance (0.0 to 1.0)
            rank: Rank for truncated SVD
            norm_type: Normalization type
            
        Returns:
            xt_updated: Updated image after avoidance step
            score: Classifier score before update
            gradient_norm: Norm of the gradient
        """
        # Ensure xt requires gradients
        xt = xt.requires_grad_(True)
        
        # Compute classifier score and gradient for 7-avoidance
        score = self.compute_classifier_score(xt, t)
        gradient = self.compute_score_gradient(xt, t)
        gradient_norm = torch.norm(gradient.flatten(1), dim=1).mean().item()
        
        # Compute natural gradient for 7-avoidance
        natural_grad = self.compute_natural_gradient(xt, t, gradient, rank=rank)
        
        # Add positive guidance toward target digits if specified
        if target_digits is not None and guidance_strength > 0:
            guidance_grad = self.compute_digit_guidance_gradient(xt, t, target_digits)
            # Combine avoidance and guidance gradients
            combined_grad = natural_grad + guidance_strength * guidance_grad
        else:
            combined_grad = natural_grad
        
        # Normalize direction
        combined_grad = self.normalize_direction(combined_grad, norm_type=norm_type)
        
        # Apply update
        xt_updated = xt + alpha * combined_grad
        
        # Detach to avoid accumulating gradients
        xt_updated = xt_updated.detach()
        
        return xt_updated, score.detach(), gradient_norm
    
    def compute_digit_guidance_gradient(self, xt, t, target_digits):
        """
        Compute gradient that guides toward specific target digits
        
        Args:
            xt: Current noisy image
            t: Timestep tensor
            target_digits: List of digits to guide toward
            
        Returns:
            guidance_gradient: Gradient pointing toward target digits
        """
        # Get x0 prediction
        x0_pred = self.compute_x0_pred(xt, t)
        x0_for_analysis = (x0_pred + 1.0) / 2.0  # Convert to [0,1]
        
        # Simple heuristic-based guidance gradients
        guidance_grad = torch.zeros_like(xt)
        
        for batch_idx in range(xt.shape[0]):
            target_digit = target_digits[batch_idx % len(target_digits)]  # Cycle through target digits
            
            # Create simple guidance patterns for different digits
            if target_digit == 0:
                # Encourage circular pattern: strengthen edges, weaken center
                center_mask = torch.zeros_like(x0_pred[batch_idx])
                center_mask[0, 10:18, 10:18] = -0.3  # Weaken center
                edge_mask = torch.zeros_like(x0_pred[batch_idx])
                edge_mask[0, 5:23, 5:8] = 0.2   # Strengthen left edge
                edge_mask[0, 5:23, 20:23] = 0.2  # Strengthen right edge
                edge_mask[0, 5:8, 8:20] = 0.2    # Strengthen top edge
                edge_mask[0, 20:23, 8:20] = 0.2  # Strengthen bottom edge
                guidance_grad[batch_idx] = center_mask + edge_mask
                
            elif target_digit == 1:
                # Encourage vertical line: strengthen center column, weaken sides
                guidance_grad[batch_idx, 0, 5:23, 12:16] = 0.3  # Strengthen center line
                guidance_grad[batch_idx, 0, 5:23, 5:10] = -0.2   # Weaken left side
                guidance_grad[batch_idx, 0, 5:23, 18:23] = -0.2  # Weaken right side
                
            elif target_digit == 3:
                # Encourage right-side curves
                guidance_grad[batch_idx, 0, 7:12, 16:22] = 0.3   # Top right curve
                guidance_grad[batch_idx, 0, 16:21, 16:22] = 0.3  # Bottom right curve
                guidance_grad[batch_idx, 0, 11:16, 8:14] = 0.2   # Middle horizontal
                guidance_grad[batch_idx, 0, 10:18, 5:10] = -0.2  # Weaken left side
                
            elif target_digit == 8:
                # Encourage two circular regions
                guidance_grad[batch_idx, 0, 6:12, 10:18] = 0.2   # Top circle
                guidance_grad[batch_idx, 0, 16:22, 10:18] = 0.2  # Bottom circle
                guidance_grad[batch_idx, 0, 13:15, 8:20] = 0.3   # Middle connection
                
            elif target_digit == 5:
                # Encourage top horizontal and bottom curve
                guidance_grad[batch_idx, 0, 5:8, 8:20] = 0.3     # Top horizontal
                guidance_grad[batch_idx, 0, 18:23, 15:22] = 0.3  # Bottom right curve
                guidance_grad[batch_idx, 0, 8:13, 5:8] = 0.2     # Left vertical
                
            else:
                # Default: just add some random positive noise to encourage diversity
                guidance_grad[batch_idx] = torch.randn_like(x0_pred[batch_idx]) * 0.1
        
        return guidance_grad
    
    def apply_avoidance_step(self, xt, t, alpha=0.01, rank=None, norm_type='l2'):
        """
        Apply one step of geometry-aware digit avoidance (backward compatibility)
        """
        return self.apply_guided_avoidance_step(xt, t, alpha, None, 0.0, rank, norm_type)
    
    def sample_with_avoidance(self, n_samples=4, start_timestep=999, end_timestep=0, 
                             avoidance_window=(800, 200), alpha=0.01, rank=None,
                             avoidance_frequency=10, show_progress=True):
        """
        Sample with geometry-aware digit avoidance
        
        Args:
            n_samples: Number of samples to generate
            start_timestep: Starting timestep
            end_timestep: Ending timestep
            avoidance_window: (start, end) timesteps for applying avoidance
            alpha: Step size for avoidance
            rank: Rank for truncated SVD
            avoidance_frequency: Apply avoidance every N steps
            show_progress: Show progress bar
            
        Returns:
            final_samples: Generated samples
            history: Generation history with scores
        """
        # Initialize with random noise
        xt = torch.randn(n_samples, 1, 28, 28).to(self.device)
        
        # History tracking
        history = {
            'timesteps': [],
            'scores': [],
            'gradient_norms': [],
            'samples': []
        }
        
        # Progress bar
        timestep_range = range(start_timestep, end_timestep - 1, -1)
        if show_progress:
            timestep_range = tqdm(timestep_range, desc="Sampling with avoidance")
            
        step_count = 0
        
        for timestep in timestep_range:
            t = torch.tensor([timestep] * n_samples, dtype=torch.long).to(self.device)
            
            # Check if we're in the avoidance window and it's time to apply avoidance
            in_window = avoidance_window[1] <= timestep <= avoidance_window[0]
            apply_avoidance = (step_count % avoidance_frequency == 0) and in_window
            
            if apply_avoidance:
                # Apply geometry-aware avoidance
                xt, score, grad_norm = self.apply_avoidance_step(
                    xt, t, alpha=alpha, rank=rank
                )
                
                # Record metrics
                history['timesteps'].append(timestep)
                history['scores'].append(score.mean().item())
                history['gradient_norms'].append(grad_norm)
                history['samples'].append(xt.clone())
                
                if show_progress:
                    timestep_range.set_postfix({
                        'Score': f'{score.mean().item():.3f}',
                        'Grad': f'{grad_norm:.3f}'
                    })
            
            # Regular diffusion step
            noise = torch.randn_like(xt).to(self.device)
            xt = self.diffusion_model._reverse_diffusion_with_clip(xt, t, noise)
            
            step_count += 1
        
        # Convert final samples to [0, 1] range
        final_samples = (xt + 1.0) / 2.0
        final_samples = torch.clamp(final_samples, 0, 1)
        
        return final_samples, history
    
    def sample_with_guided_avoidance(self, n_samples=4, target_digits=None, guidance_strength=0.3,
                                   start_timestep=999, end_timestep=0, 
                                   avoidance_window=(800, 200), alpha=0.01, rank=None,
                                   avoidance_frequency=10, show_progress=True):
        """
        Sample with geometry-aware digit avoidance plus positive guidance toward specific digits
        
        Args:
            n_samples: Number of samples to generate
            target_digits: List of digits to guide toward (e.g., [0, 1, 3, 8])
            guidance_strength: Strength of positive guidance (0.0 to 1.0)
            start_timestep: Starting timestep
            end_timestep: Ending timestep
            avoidance_window: (start, end) timesteps for applying avoidance
            alpha: Step size for avoidance
            rank: Rank for truncated SVD
            avoidance_frequency: Apply avoidance every N steps
            show_progress: Show progress bar
            
        Returns:
            final_samples: Generated samples
            history: Generation history with scores
        """
        # Default target digits if none specified
        if target_digits is None:
            target_digits = [0, 1, 3, 5, 8]  # Common non-7 digits
        
        # Initialize with random noise
        xt = torch.randn(n_samples, 1, 28, 28).to(self.device)
        
        # History tracking
        history = {
            'timesteps': [],
            'scores': [],
            'gradient_norms': [],
            'samples': [],
            'target_digits': target_digits,
            'guidance_strength': guidance_strength
        }
        
        # Progress bar
        timestep_range = range(start_timestep, end_timestep - 1, -1)
        if show_progress:
            timestep_range = tqdm(timestep_range, desc=f"Guided sampling (avoid 7 → {target_digits})")
            
        step_count = 0
        
        for timestep in timestep_range:
            t = torch.tensor([timestep] * n_samples, dtype=torch.long).to(self.device)
            
            # Check if we're in the avoidance window and it's time to apply avoidance
            in_window = avoidance_window[1] <= timestep <= avoidance_window[0]
            apply_avoidance = (step_count % avoidance_frequency == 0) and in_window
            
            if apply_avoidance:
                # Apply geometry-aware avoidance with positive guidance
                xt, score, grad_norm = self.apply_guided_avoidance_step(
                    xt, t, alpha=alpha, target_digits=target_digits, 
                    guidance_strength=guidance_strength, rank=rank
                )
                
                # Record metrics
                history['timesteps'].append(timestep)
                history['scores'].append(score.mean().item())
                history['gradient_norms'].append(grad_norm)
                history['samples'].append(xt.clone())
                
                if show_progress:
                    timestep_range.set_postfix({
                        'Score': f'{score.mean().item():.3f}',
                        'Grad': f'{grad_norm:.3f}',
                        'Guide': f'{guidance_strength:.2f}'
                    })
            
            # Regular diffusion step
            noise = torch.randn_like(xt).to(self.device)
            xt = self.diffusion_model._reverse_diffusion_with_clip(xt, t, noise)
            
            step_count += 1
        
        # Convert final samples to [0, 1] range
        final_samples = (xt + 1.0) / 2.0
        final_samples = torch.clamp(final_samples, 0, 1)
        
        return final_samples, history

# Convenience functions
def load_avoidance_system(diffusion_path="results/steps_00046900.pt", 
                         classifier_path="digit_classifier.pt", 
                         device="cpu"):
    """Load the geometry-aware avoidance system"""
    return GeometryAwareDigitAvoidance(diffusion_path, classifier_path, device)

def sample_avoiding_digit(target_digit=7, n_samples=4, alpha=0.01, device="cpu"):
    """
    Simple function to generate samples that avoid a specific digit
    
    Args:
        target_digit: Digit to avoid
        n_samples: Number of samples
        alpha: Avoidance strength
        device: Device to use
        
    Returns:
        samples: Generated samples avoiding the target digit
    """
    system = load_avoidance_system(device=device)
    system.target_digit = target_digit
    
    samples, history = system.sample_with_avoidance(
        n_samples=n_samples,
        alpha=alpha,
        avoidance_window=(800, 100),  # Apply avoidance in this timestep range
        avoidance_frequency=5  # Every 5 steps
    )
    
    return samples, history

if __name__ == "__main__":
    print("Geometry-Aware Digit Avoidance System")
    print("=====================================")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load the system
    print("Loading avoidance system...")
    system = load_avoidance_system(device=device)
    
    # Test sampling
    print("Generating samples with 7-avoidance...")
    samples, history = system.sample_with_avoidance(
        n_samples=4,  # Generate multiple samples
        start_timestep=200,  # Slightly longer for better quality
        alpha=0.05,
        avoidance_window=(150, 30),
        avoidance_frequency=5,
        show_progress=True
    )
    
    print(f"Generated {samples.shape[0]} samples")
    print(f"Final scores (lower = less 7-like): {[f'{s:.3f}' for s in history['scores'][-5:]]}")
    
    # Test classifier on final samples
    final_scores = system.classifier(samples)
    probabilities = torch.sigmoid(final_scores).detach().cpu().numpy()
    
    print("\nFinal classifier results:")
    for i, prob in enumerate(probabilities):
        print(f"Sample {i+1}: {prob[0]:.3f} probability of being a 7")
    
    print("\nGeometry-aware avoidance system ready!")