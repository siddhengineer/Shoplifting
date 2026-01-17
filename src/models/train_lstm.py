"""
LSTM Behavior Model Training Script
Train the LSTM model for behavioral analysis
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import os
from shoplifting_detector import LSTMBehaviorAnalyzer

def generate_synthetic_data(num_samples=1000, sequence_length=30):
    """Generate synthetic behavioral data for training"""
    
    # Features: [center_x, center_y, width, height, aspect_ratio, area]
    data = []
    labels = []
    
    for _ in range(num_samples):
        # Generate different behavior patterns
        behavior_type = np.random.choice([0, 1, 2])  # Normal, Suspicious, Shoplifting
        
        if behavior_type == 0:  # Normal behavior
            # Smooth, consistent movement
            base_x = np.random.uniform(0.2, 0.8)
            base_y = np.random.uniform(0.3, 0.7)
            
            sequence = []
            for i in range(sequence_length):
                # Small random variations
                x = base_x + np.random.normal(0, 0.02)
                y = base_y + np.random.normal(0, 0.02)
                w = np.random.uniform(0.05, 0.15)
                h = np.random.uniform(0.15, 0.25)
                aspect_ratio = w / h
                area = w * h
                
                sequence.append([x, y, w, h, aspect_ratio, area])
            
        elif behavior_type == 1:  # Suspicious behavior
            # Erratic movement, loitering
            base_x = np.random.uniform(0.1, 0.9)
            base_y = np.random.uniform(0.2, 0.8)
            
            sequence = []
            for i in range(sequence_length):
                # More erratic movement
                x = base_x + np.random.normal(0, 0.05)
                y = base_y + np.random.normal(0, 0.05)
                w = np.random.uniform(0.04, 0.18)
                h = np.random.uniform(0.12, 0.28)
                aspect_ratio = w / h
                area = w * h
                
                sequence.append([x, y, w, h, aspect_ratio, area])
        
        else:  # Shoplifting behavior
            # Quick movements, size changes (concealment)
            base_x = np.random.uniform(0.1, 0.9)
            base_y = np.random.uniform(0.2, 0.8)
            
            sequence = []
            for i in range(sequence_length):
                # Sudden movements and size changes
                if i > sequence_length // 2:  # Concealment phase
                    x = base_x + np.random.normal(0, 0.08)
                    y = base_y + np.random.normal(0, 0.08)
                    w = np.random.uniform(0.06, 0.20)  # Size increase
                    h = np.random.uniform(0.18, 0.32)
                else:
                    x = base_x + np.random.normal(0, 0.03)
                    y = base_y + np.random.normal(0, 0.03)
                    w = np.random.uniform(0.04, 0.12)
                    h = np.random.uniform(0.12, 0.22)
                
                aspect_ratio = w / h
                area = w * h
                sequence.append([x, y, w, h, aspect_ratio, area])
        
        data.append(sequence)
        labels.append(behavior_type)
    
    return np.array(data), np.array(labels)

def train_lstm_model():
    """Train the LSTM behavioral analysis model"""
    
    # Generate training data
    print("Generating synthetic training data...")
    X_train, y_train = generate_synthetic_data(num_samples=2000, sequence_length=30)
    X_val, y_val = generate_synthetic_data(num_samples=500, sequence_length=30)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.LongTensor(y_val)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize model
    model = LSTMBehaviorAnalyzer(input_size=6, hidden_size=64, num_layers=2, num_classes=3)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Training loop
    num_epochs = 50
    best_val_acc = 0.0
    
    print("Starting training...")
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
        
        # Calculate accuracies
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        
        print(f'Epoch [{epoch+1}/{num_epochs}]')
        print(f'Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 50)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'src/models/lstm_behavior.pth')
            print(f'New best model saved with validation accuracy: {val_acc:.2f}%')
    
    print(f"Training completed! Best validation accuracy: {best_val_acc:.2f}%")

if __name__ == "__main__":
    # Create models directory if it doesn't exist
    os.makedirs('src/models', exist_ok=True)
    
    # Train the model
    train_lstm_model()