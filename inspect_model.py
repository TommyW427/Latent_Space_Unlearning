import torch
import os

def inspect_checkpoint():
    # Find latest checkpoint
    results_dir = "results"
    pt_files = [f for f in os.listdir(results_dir) if f.endswith('.pt')]
    pt_files.sort(key=lambda x: int(x.split('_')[1].split('.')[0]))
    latest_file = os.path.join(results_dir, pt_files[-1])
    
    print(f"Inspecting: {latest_file}")
    
    # Load checkpoint
    checkpoint = torch.load(latest_file, map_location='cpu')
    
    print(f"\nCheckpoint keys: {list(checkpoint.keys())}")
    
    # Check what's in model_ema
    if 'model_ema' in checkpoint:
        print(f"\nmodel_ema keys (first 10):")
        model_ema_keys = list(checkpoint['model_ema'].keys())[:10]
        for key in model_ema_keys:
            print(f"  {key}")
            
        print(f"\nTotal model_ema parameters: {len(checkpoint['model_ema'].keys())}")
            
    # Check what's in model
    if 'model' in checkpoint:
        print(f"\nmodel keys (first 10):")
        model_keys = list(checkpoint['model'].keys())[:10]
        for key in model_keys:
            print(f"  {key}")
        
        print(f"\nTotal model parameters: {len(checkpoint['model'].keys())}")

if __name__ == "__main__":
    inspect_checkpoint()