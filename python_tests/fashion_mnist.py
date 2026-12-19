import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from loss_func.loss1 import *
from my_layers.conv_add import *
from act_func.act1 import *

# python3 -m python_tests.fashion_mnist

class dataset(Dataset):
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

class only_conv(nn.Module): # stuck at 92-93%
    """
    epoch count = 5 + relu:
    cross entropy - 92.8% accuracy
    MSE - 92.5% accuracy

    cross entropy + 5 epoch:
    relu - 92.8%
    LeakyReLU - 91.75%
    cosa - 91%

    without batch norm:
    gets stuck at 91%

    """
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # Out: 16 x 28 x 28
            nn.BatchNorm2d(16),
            nn.ReLU(),
            
            #cosa(),
            nn.MaxPool2d(2, 2),                          # Out: 16 x 14 x 14

            # conv_add([2,2,7,7], 16), # accuracy stays at 91.5%
            # nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            #cosa(),
            nn.MaxPool2d(2, 2),                           # Out: 32 x 7 x 7
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10) # 10 classes
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

class extended_conv(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), # Out: 16 x 28 x 28
            nn.BatchNorm2d(16),
            cosa(),
            nn.MaxPool2d(2,2), # Out: 32 x 14 x 14
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            cosa(),
            nn.MaxPool2d(2,2), # Out: 32 x 7 x 7
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Out: 32 x 7 x 7
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64 * 2 * 2),
            nn.ReLU(),
            nn.Linear(64 * 2 * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.classifier(x)
        return x

def test(train_path, test_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    train_dataset = dataset(train_path)
    test_dataset = dataset(test_path)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model_only_conv = only_conv().to(device)
    model_extended_conv = extended_conv().to(device)

    model = model_extended_conv
    
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

    total_epochs = 20
    
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=1e-2, 
        steps_per_epoch=len(train_loader), 
        epochs=total_epochs
    )

    print("\nStarting Training")

    for epoch in range(1, total_epochs+1):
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
        print(f"Epoch [{epoch}/{total_epochs}] | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")
    

if __name__ == '__main__':
    train_csv_path = 'dataset/fashion-mnist_train.csv'
    test_csv_path = 'dataset/fashion-mnist_test.csv'
    test(train_csv_path, test_csv_path)