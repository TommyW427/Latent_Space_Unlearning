import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms 
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import Adam
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from model import MNISTDiffusion
from tqdm import tqdm
import os

class MidwayDiffusionExtractor:
    def __init__(self, model, timesteps=1000):
        self.model = model
        self.timesteps = timesteps
        self.halfway_step = timesteps // 2
        
    @torch.no_grad()
    def extract_midway_representations(self, x, device='cuda'):
        """Extract representations halfway through the reverse diffusion process"""
        batch_size = x.shape[0]
        x_t = torch.randn((batch_size, 1, 28, 28)).to(device)
        
        # Forward to halfway point
        for i in tqdm(range(self.timesteps-1, self.halfway_step-1, -1), desc="Diffusing to midway point"):
            noise = torch.randn_like(x_t).to(device)
            t = torch.tensor([i for _ in range(batch_size)]).to(device)
            x_t = self.model._reverse_diffusion_with_clip(x_t, t, noise)
            
        return x_t
    
    @torch.no_grad()
    def extract_encoder_features(self, x, layer_name='mid_block'):
        """Extract intermediate features from the U-Net encoder"""
        self.model.eval()
        features = {}
        
        def hook_fn(name):
            def hook(module, input, output):
                features[name] = output.detach()
            return hook
        
        # Register hooks
        hooks = []
        if layer_name == 'mid_block':
            hooks.append(self.model.model.mid_block.register_forward_hook(hook_fn('mid_block')))
        
        # Forward pass with dummy timestep
        t = torch.randint(0, self.timesteps, (x.shape[0],)).to(x.device)
        _ = self.model.model(x, t)
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
            
        return features[layer_name] if layer_name in features else None

class LatentClassifier(nn.Module):
    def __init__(self, input_dim, num_classes=10):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.classifier(x)

def create_mnist_dataloader(batch_size=64, subset_size=1000):
    """Create MNIST dataloader with subset for analysis"""
    preprocess = transforms.Compose([
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    dataset = MNIST(root="./mnist_data", train=True, download=True, transform=preprocess)
    
    # Create a balanced subset
    indices = []
    class_counts = {i: 0 for i in range(10)}
    samples_per_class = subset_size // 10
    
    for idx, (_, label) in enumerate(dataset):
        if class_counts[label] < samples_per_class:
            indices.append(idx)
            class_counts[label] += 1
        if len(indices) >= subset_size:
            break
    
    subset = torch.utils.data.Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=False)

def visualize_latent_space(features, labels, method='tsne', title="Latent Space Visualization"):
    """Create t-SNE or PCA visualization of latent representations"""
    # Flatten features for dimensionality reduction
    features_flat = features.reshape(features.shape[0], -1)
    
    print(f"Original feature shape: {features.shape}")
    print(f"Flattened feature shape: {features_flat.shape}")
    
    if method == 'tsne':
        # First reduce dimensionality with PCA if features are too high-dimensional
        if features_flat.shape[1] > 50:
            pca = PCA(n_components=50)
            features_reduced = pca.fit_transform(features_flat)
            print(f"PCA reduced shape: {features_reduced.shape}")
        else:
            features_reduced = features_flat
            
        embeddings = TSNE(n_components=2, random_state=42, perplexity=30).fit_transform(features_reduced)
    else:  # PCA
        pca = PCA(n_components=2)
        embeddings = pca.fit_transform(features_flat)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1], c=labels, cmap='tab10', alpha=0.7)
    plt.colorbar(scatter)
    plt.title(f"{title} ({method.upper()})")
    plt.xlabel(f"{method.upper()} Component 1")
    plt.ylabel(f"{method.upper()} Component 2")
    
    # Add legend
    for i in range(10):
        mask = labels == i
        if mask.sum() > 0:
            plt.scatter(embeddings[mask, 0][0], embeddings[mask, 1][0], 
                       c=f'C{i}', label=f'Digit {i}', s=100, edgecolors='black')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    
    return embeddings

def train_classifier(features, labels, num_epochs=50):
    """Train a classifier on the latent representations"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Determine input dimension
    if len(features.shape) == 4:  # NCHW format
        input_dim = features.shape[1]
    else:
        input_dim = features.shape[1] if len(features.shape) == 2 else features.shape[-1]
    
    classifier = LatentClassifier(input_dim).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(classifier.parameters(), lr=0.001)
    
    # Create dataset
    dataset = TensorDataset(features, labels)
    
    # Split into train/test
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Training loop
    classifier.train()
    train_losses = []
    train_accuracies = []
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        correct = 0
        total = 0
        
        for batch_features, batch_labels in train_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(batch_features)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
        
        avg_loss = epoch_loss / len(train_loader)
        accuracy = 100 * correct / total
        train_losses.append(avg_loss)
        train_accuracies.append(accuracy)
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
    
    # Evaluation
    classifier.eval()
    all_predictions = []
    all_labels = []
    test_accuracy = 0
    
    with torch.no_grad():
        correct = 0
        total = 0
        for batch_features, batch_labels in test_loader:
            batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)
            outputs = classifier(batch_features)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            
            total += batch_labels.size(0)
            correct += (predicted == batch_labels).sum().item()
        
        test_accuracy = 100 * correct / total
    
    print(f'Final Test Accuracy: {test_accuracy:.2f}%')
    
    # Plot training curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies)
    plt.title('Training Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    
    plt.tight_layout()
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=range(10), yticklabels=range(10))
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    # Classification report
    print("Classification Report:")
    print(classification_report(all_labels, all_predictions, target_names=[str(i) for i in range(10)]))
    
    return classifier, test_accuracy

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load trained model
    model = MNISTDiffusion(timesteps=1000, image_size=28, in_channels=1, base_dim=64, dim_mults=[2,4]).to(device)
    
    # Load the most recent checkpoint
    checkpoint_path = "results/steps_00046900.pt"
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Handle EMA model loading - remove 'module.' prefix from keys
        if "model_ema" in checkpoint:
            ema_state_dict = checkpoint["model_ema"]
            # Remove 'module.' prefix from EMA state dict keys and filter out EMA-specific keys
            fixed_state_dict = {}
            for key, value in ema_state_dict.items():
                if key in ['n_averaged']:  # Skip EMA-specific keys
                    continue
                if key.startswith('module.'):
                    fixed_key = key[7:]  # Remove 'module.' prefix
                    fixed_state_dict[fixed_key] = value
                else:
                    fixed_state_dict[key] = value
            model.load_state_dict(fixed_state_dict, strict=False)
        else:
            model.load_state_dict(checkpoint["model"])
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("No checkpoint found! Please train the model first.")
        return
    
    model.eval()
    
    # Create dataloader
    dataloader = create_mnist_dataloader(batch_size=16, subset_size=500)
    print("Created MNIST dataloader with 500 samples")
    
    # Initialize extractor
    extractor = MidwayDiffusionExtractor(model, timesteps=1000)
    
    # Extract features and labels
    all_features = []
    all_labels = []
    all_midway_features = []
    
    print("Extracting features...")
    for batch_images, batch_labels in tqdm(dataloader, desc="Processing batches"):
        batch_images = batch_images.to(device)
        
        # Extract encoder features (from U-Net middle block)
        encoder_features = extractor.extract_encoder_features(batch_images, 'mid_block')
        if encoder_features is not None:
            all_features.append(encoder_features.cpu())
        
        # Extract midway diffusion representations
        midway_features = extractor.extract_midway_representations(batch_images, device)
        all_midway_features.append(midway_features.cpu())
        
        all_labels.append(batch_labels)
    
    # Concatenate all features
    if all_features:
        encoder_features = torch.cat(all_features, dim=0)
        print(f"Encoder features shape: {encoder_features.shape}")
    
    midway_features = torch.cat(all_midway_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    
    print(f"Midway features shape: {midway_features.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # Create visualizations
    print("\nCreating latent space visualizations...")
    
    # 1. Visualize encoder features (if available)
    if all_features:
        plt.figure(figsize=(15, 6))
        plt.subplot(1, 2, 1)
        embeddings_encoder_tsne = visualize_latent_space(
            encoder_features.numpy(), labels.numpy(), 
            method='tsne', title="U-Net Encoder Features"
        )
        plt.subplot(1, 2, 2)
        embeddings_encoder_pca = visualize_latent_space(
            encoder_features.numpy(), labels.numpy(), 
            method='pca', title="U-Net Encoder Features"
        )
        plt.suptitle("U-Net Encoder Latent Space Analysis", fontsize=16)
        plt.tight_layout()
        plt.savefig('encoder_latent_space.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    # 2. Visualize midway diffusion features  
    plt.figure(figsize=(15, 6))
    plt.subplot(1, 2, 1)
    embeddings_midway_tsne = visualize_latent_space(
        midway_features.numpy(), labels.numpy(), 
        method='tsne', title="Midway Diffusion States"
    )
    plt.subplot(1, 2, 2)
    embeddings_midway_pca = visualize_latent_space(
        midway_features.numpy(), labels.numpy(), 
        method='pca', title="Midway Diffusion States"
    )
    plt.suptitle("Halfway-Through Reverse Diffusion Latent Space Analysis", fontsize=16)
    plt.tight_layout()
    plt.savefig('midway_diffusion_latent_space.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Train classifiers
    print("\nTraining classifiers...")
    
    if all_features:
        print("Training classifier on U-Net encoder features...")
        encoder_classifier, encoder_accuracy = train_classifier(encoder_features, labels, num_epochs=50)
    
    print("Training classifier on midway diffusion features...")
    midway_classifier, midway_accuracy = train_classifier(midway_features, labels, num_epochs=50)
    
    # Summary
    print("\n" + "="*50)
    print("LATENT SPACE ANALYSIS SUMMARY")
    print("="*50)
    if all_features:
        print(f"U-Net Encoder Features Classifier Accuracy: {encoder_accuracy:.2f}%")
    print(f"Midway Diffusion Classifier Accuracy: {midway_accuracy:.2f}%")
    print("="*50)
    
    # Save results
    results = {
        'midway_accuracy': midway_accuracy,
        'midway_features_shape': midway_features.shape,
        'labels_distribution': {i: (labels == i).sum().item() for i in range(10)}
    }
    
    if all_features:
        results['encoder_accuracy'] = encoder_accuracy
        results['encoder_features_shape'] = encoder_features.shape
    
    torch.save(results, 'latent_analysis_results.pt')
    print("Results saved to 'latent_analysis_results.pt'")

if __name__ == "__main__":
    main()