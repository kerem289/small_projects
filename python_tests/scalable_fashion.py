import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from my_layers.scalable import *
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np


class MNISTCSVDataset(Dataset):
    """
    Assumes CSV format where:
    - The first column is the label (0-9)
    - The remaining 784 columns are pixel values (0-255)
    """
    def __init__(self, csv_file, transform=None):
        print(f"Loading {csv_file} into memory...")
        df = pd.read_csv(csv_file)
        self.labels = df.iloc[:, 0].values.astype(np.int64)
        self.images = df.iloc[:, 1:].values.reshape(-1, 28, 28).astype(np.float32)
        self.images /= 255.0
        
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        image = torch.tensor(image).unsqueeze(0)
        label = torch.tensor(label)
        
        if self.transform:
            image = self.transform(image)
            
        return image, label
    
class scalable_mnist(nn.Module):
    def __init__(self, deploy=False):
        super().__init__()
        self.wait_until = 5
        self.max_epochs = 10
        self.conv1 = scalable_conv(1, 8, self.wait_until, self.max_epochs, deploy=deploy)
        # 14 x 14
        self.conv2 = scalable_conv(8, 16, self.wait_until, self.max_epochs, deploy=deploy)
        self.conv3 = scalable_conv(16, 8, self.wait_until, self.max_epochs, deploy=deploy) # 8 x 7 x 7

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(392, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = F.max_pool2d(x, 2, 2)
        x = self.conv2(x)
        x = F.max_pool2d(x, 2, 2)
        x = self.conv3(x)
        x = self.classifier(x)
        return x

def run_fast_mnist_training(train_csv_path, test_csv_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_dataset = MNISTCSVDataset(train_csv_path)
    test_dataset = MNISTCSVDataset(test_csv_path)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model = scalable_mnist().to(device)
    criterion = nn.CrossEntropyLoss()

    total_epochs = 10
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-2, weight_decay=8e-3)
    
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=1e-2, 
        steps_per_epoch=len(train_loader), 
        epochs=total_epochs
    )

    print("\nStarting Fast Training Pipeline...")
    for epoch in range(1, total_epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            running_loss += loss.item() * images.size(0)
            
        epoch_loss = running_loss / len(train_dataset)
        
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        accuracy = 100 * correct / total
        print(f"Epoch [{epoch}/3] | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")

        for m in model.modules(): # !! must be called
            if isinstance(m, scalable_conv):
                m.step_epoch()
            
        
    torch.save(model.state_dict(), 'mnist.pth')

def run_val(model, device, test_csv_path):
    
    test_dataset = MNISTCSVDataset(test_csv_path)

    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss()
    #total_epochs = 10

    model.conv1.lock_attention()
    model.conv2.lock_attention()
    model.conv3.lock_attention()

    print(model.conv1.active_layers)

    print("\nStarting evaluation...")
    for epoch in range(1, 2):        
        model.eval()
        #model.conv1.get_equivalent()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        accuracy = 100 * correct / total
        print(f"Test Accuracy: {accuracy:.2f}%")


        
    #torch.save(model.state_dict(), 'mnist_fused.pth')

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = scalable_mnist(deploy=True).to(device)
    model.load_state_dict(torch.load("mnist_fused.pth", weights_only=True))
    test_csv_path = 'dataset/mnist_train.csv'
    model.eval()
    run_val(model, device, test_csv_path)

    exit(0)
    train_csv_path = 'dataset/mnist_train.csv'
    
    run_fast_mnist_training(train_csv_path, test_csv_path)