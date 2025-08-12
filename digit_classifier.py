import torch
import torch.nn as nn
import torch.nn.functional as F

class DigitClassifier(nn.Module):
    """Binary classifier to determine if an MNIST digit is a 7 or not"""
    
    def __init__(self, input_size=28*28, hidden_sizes=[128, 64], dropout_rate=0.2):
        super(DigitClassifier, self).__init__()
        
        self.input_size = input_size
        self.flatten = nn.Flatten()
        
        # Build layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate)
            ])
            prev_size = hidden_size
            
        # Output layer (binary classification)
        layers.append(nn.Linear(prev_size, 1))
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, x):
        # x should be in shape (batch_size, 1, 28, 28) or (batch_size, 28, 28)
        if len(x.shape) == 4:
            x = x.squeeze(1)  # Remove channel dimension if present
        
        x = self.flatten(x)
        logit = self.classifier(x)
        return logit  # Return raw logit, apply sigmoid during training/inference
    
    def predict_proba(self, x):
        """Return probability that input is a 7"""
        with torch.no_grad():
            logit = self.forward(x)
            prob = torch.sigmoid(logit)
            return prob
            
    def predict(self, x, threshold=0.5):
        """Return binary prediction (1 if 7, 0 if not 7)"""
        prob = self.predict_proba(x)
        return (prob > threshold).long()

class CNNDigitClassifier(nn.Module):
    """Convolutional binary classifier for better performance"""
    
    def __init__(self, dropout_rate=0.25):
        super(CNNDigitClassifier, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Fully connected layers
        # After 2 pooling operations: 28x28 -> 14x14 -> 7x7
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)  # Binary output
        
        self.dropout = nn.Dropout(dropout_rate)
        
    def forward(self, x):
        # Ensure input has channel dimension
        if len(x.shape) == 3:
            x = x.unsqueeze(1)  # Add channel dimension
            
        # Convolutional layers
        x = self.pool(F.relu(self.conv1(x)))  # 28x28 -> 14x14
        x = self.pool(F.relu(self.conv2(x)))  # 14x14 -> 7x7
        x = F.relu(self.conv3(x))             # 7x7 -> 7x7
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x
    
    def predict_proba(self, x):
        """Return probability that input is a 7"""
        with torch.no_grad():
            logit = self.forward(x)
            prob = torch.sigmoid(logit)
            return prob
            
    def predict(self, x, threshold=0.5):
        """Return binary prediction (1 if 7, 0 if not 7)"""
        prob = self.predict_proba(x)
        return (prob > threshold).long()

def create_binary_labels(labels, target_digit=7):
    """
    Convert MNIST labels to binary labels (1 if target_digit, 0 otherwise)
    
    Args:
        labels: Original MNIST labels (0-9)
        target_digit: Digit to classify as positive (default: 7)
        
    Returns:
        binary_labels: Binary labels (1 if target_digit, 0 otherwise)
    """
    return (labels == target_digit).float()

if __name__ == "__main__":
    # Test the models
    print("Testing Digit Classifier Models")
    
    # Create sample data
    batch_size = 32
    sample_images = torch.randn(batch_size, 1, 28, 28)  # Random MNIST-like images
    sample_labels = torch.randint(0, 10, (batch_size,))  # Random labels 0-9
    
    # Test MLP classifier
    print("\n=== MLP Classifier ===")
    mlp_model = DigitClassifier()
    mlp_output = mlp_model(sample_images)
    mlp_probs = mlp_model.predict_proba(sample_images)
    mlp_preds = mlp_model.predict(sample_images)
    
    print(f"MLP Model parameters: {sum(p.numel() for p in mlp_model.parameters())}")
    print(f"MLP Output shape: {mlp_output.shape}")
    print(f"MLP Probabilities shape: {mlp_probs.shape}")
    print(f"MLP Predictions shape: {mlp_preds.shape}")
    
    # Test CNN classifier
    print("\n=== CNN Classifier ===")
    cnn_model = CNNDigitClassifier()
    cnn_output = cnn_model(sample_images)
    cnn_probs = cnn_model.predict_proba(sample_images)
    cnn_preds = cnn_model.predict(sample_images)
    
    print(f"CNN Model parameters: {sum(p.numel() for p in cnn_model.parameters())}")
    print(f"CNN Output shape: {cnn_output.shape}")
    print(f"CNN Probabilities shape: {cnn_probs.shape}")
    print(f"CNN Predictions shape: {cnn_preds.shape}")
    
    # Test binary label creation
    print("\n=== Binary Labels ===")
    binary_labels = create_binary_labels(sample_labels, target_digit=7)
    print(f"Original labels: {sample_labels[:10]}")
    print(f"Binary labels (7 vs not-7): {binary_labels[:10]}")
    print(f"Number of 7s: {binary_labels.sum().item()}/{len(binary_labels)}")
    
    print("\nModels created successfully!")