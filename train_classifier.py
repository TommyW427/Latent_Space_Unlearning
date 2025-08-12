import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms
from digit_classifier import DigitClassifier, CNNDigitClassifier, create_binary_labels
import argparse
import os
from tqdm import tqdm
import matplotlib.pyplot as plt

def create_mnist_dataloaders(batch_size=128, image_size=28, num_workers=4):
    """Create MNIST dataloaders with preprocessing for classification"""
    
    # Preprocessing for classification (normalize to [0,1])
    preprocess = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        # No normalization to [-1,1] since classifier expects [0,1]
    ])

    train_dataset = MNIST(root="./mnist_data",
                         train=True,
                         download=True,
                         transform=preprocess)
    
    test_dataset = MNIST(root="./mnist_data",
                        train=False,
                        download=True,
                        transform=preprocess)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, test_loader

def calculate_accuracy(model, dataloader, device, target_digit=7):
    """Calculate accuracy on a dataset"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            binary_labels = create_binary_labels(labels, target_digit)
            
            predictions = model.predict(images)
            correct += (predictions.squeeze() == binary_labels).sum().item()
            total += labels.size(0)
    
    return correct / total

def calculate_metrics(model, dataloader, device, target_digit=7):
    """Calculate detailed metrics: accuracy, precision, recall, F1"""
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            binary_labels = create_binary_labels(labels, target_digit)
            
            predictions = model.predict(images).squeeze()
            
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(binary_labels.cpu().numpy())
    
    all_preds = torch.tensor(all_preds)
    all_labels = torch.tensor(all_labels)
    
    # Calculate confusion matrix components
    tp = ((all_preds == 1) & (all_labels == 1)).sum().item()
    tn = ((all_preds == 0) & (all_labels == 0)).sum().item()
    fp = ((all_preds == 1) & (all_labels == 0)).sum().item()
    fn = ((all_preds == 0) & (all_labels == 1)).sum().item()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
    }

def train_classifier(model, train_loader, test_loader, device, epochs=10, lr=0.001, target_digit=7):
    """Train the binary classifier"""
    
    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
    
    # Training history
    train_losses = []
    train_accuracies = []
    test_accuracies = []
    
    print(f"Training classifier to detect digit {target_digit}")
    print(f"Model has {sum(p.numel() for p in model.parameters())} parameters")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        # Training loop
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}')
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            binary_labels = create_binary_labels(labels, target_digit).unsqueeze(1)  # Add dimension for BCELoss
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, binary_labels)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            predictions = (torch.sigmoid(outputs) > 0.5).float()
            correct_train += (predictions == binary_labels).sum().item()
            total_train += labels.size(0)
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100*correct_train/total_train:.2f}%'
            })
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(train_loader)
        train_acc = correct_train / total_train
        test_acc = calculate_accuracy(model, test_loader, device, target_digit)
        
        train_losses.append(epoch_loss)
        train_accuracies.append(train_acc)
        test_accuracies.append(test_acc)
        
        # Step scheduler
        scheduler.step()
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {epoch_loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}')
        print(f'  Learning Rate: {scheduler.get_last_lr()[0]:.6f}')
    
    return {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies, 
        'test_accuracies': test_accuracies
    }

def plot_training_history(history, save_path=None):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss plot
    ax1.plot(history['train_losses'], label='Train Loss', color='blue')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy plot
    ax2.plot(history['train_accuracies'], label='Train Accuracy', color='blue')
    ax2.plot(history['test_accuracies'], label='Test Accuracy', color='red')
    ax2.set_title('Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training plot saved to {save_path}")
    
    plt.show()

def parse_args():
    parser = argparse.ArgumentParser(description="Train binary digit classifier")
    parser.add_argument('--model_type', type=str, choices=['mlp', 'cnn'], default='cnn',
                       help='Model architecture to use')
    parser.add_argument('--target_digit', type=int, default=7,
                       help='Target digit to classify (default: 7)')
    parser.add_argument('--epochs', type=int, default=15,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cpu, cuda)')
    parser.add_argument('--save_model', type=str, default='digit_classifier.pt',
                       help='Path to save trained model')
    parser.add_argument('--save_plot', type=str, default='classifier_training.png',
                       help='Path to save training plot')
    
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Device setup
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    print(f"Training {args.model_type.upper()} model to classify digit {args.target_digit}")
    
    # Load data
    print("Loading MNIST dataset...")
    train_loader, test_loader = create_mnist_dataloaders(batch_size=args.batch_size)
    
    # Create model
    if args.model_type == 'mlp':
        model = DigitClassifier()
    else:  # cnn
        model = CNNDigitClassifier()
    
    model = model.to(device)
    
    # Train model
    print("Starting training...")
    history = train_classifier(
        model, train_loader, test_loader, device, 
        epochs=args.epochs, lr=args.lr, target_digit=args.target_digit
    )
    
    # Final evaluation
    print("\nFinal evaluation on test set:")
    metrics = calculate_metrics(model, test_loader, device, args.target_digit)
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1']:.4f}")
    print(f"Confusion Matrix: TP={metrics['tp']}, TN={metrics['tn']}, FP={metrics['fp']}, FN={metrics['fn']}")
    
    # Save model
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_type': args.model_type,
        'target_digit': args.target_digit,
        'final_metrics': metrics,
        'training_history': history
    }
    
    torch.save(checkpoint, args.save_model)
    print(f"Model saved to {args.save_model}")
    
    # Plot training history
    plot_training_history(history, args.save_plot)
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()