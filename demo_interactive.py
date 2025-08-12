#!/usr/bin/env python3
import torch
from interactive_diffusion import InteractiveDiffusionViewer
import os

def find_model_file():
    """Find a suitable model file in the directory"""
    # Look for the latest model in results directory
    if os.path.exists('results'):
        pt_files = [f for f in os.listdir('results') if f.endswith('.pt')]
        if pt_files:
            # Sort by step number and take the latest
            pt_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
            return os.path.join('results', pt_files[-1])
    
    # Fallback to other possible files
    possible_files = [
        "mnist_diffusion_model.pth",
        "model.pth", 
        "checkpoint.pth",
        "best_model.pth"
    ]
    
    for filename in possible_files:
        if os.path.exists(filename):
            return filename
    
    # Look for any .pth files
    pth_files = [f for f in os.listdir('.') if f.endswith('.pth')]
    if pth_files:
        return pth_files[0]
    
    return None

def main():
    print("Interactive Diffusion Generation Demo")
    print("=====================================")
    
    # Find model file
    model_path = find_model_file()
    if model_path is None:
        print("No model file found!")
        print("Please train a model first using train_mnist.py")
        return
        
    print(f"Using model: {model_path}")
    
    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    try:
        print("\nStarting interactive viewer...")
        print("\nControls:")
        print("- 'Next Step': Advance one diffusion step (from noise to image)")
        print("- 'Prev Step': Go back one step in the sequence")
        print("- 'Reset': Start over with new random noise") 
        print("- 'Jump 50': Advance 50 steps quickly")
        print("- 'Auto Play': Automatically step through generation")
        print("- Slider: Jump to any step in the process")
        print("\nClose the window when done.")
        
        viewer = InteractiveDiffusionViewer(model_path, device=device)
        viewer.show()
        
    except Exception as e:
        print(f"Error running interactive viewer: {e}")
        print("Make sure matplotlib has GUI backend support")

if __name__ == "__main__":
    main()