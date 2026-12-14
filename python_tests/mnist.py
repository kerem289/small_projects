import torch
import torch.nn as nn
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


class FastMNISTCNN(nn.Module):
    def __init__(self):
        super(FastMNISTCNN, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # Out: 16 x 28 x 28
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # Out: 16 x 14 x 14

            nn.Conv2d(16, 32, kernel_size=3, padding=1), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)                           # Out: 32 x 7 x 7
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


def run_fast_mnist_training(train_csv_path, test_csv_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    train_dataset = MNISTCSVDataset(train_csv_path)
    test_dataset = MNISTCSVDataset(test_csv_path)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    model = FastMNISTCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=1e-2, 
        steps_per_epoch=len(train_loader), 
        epochs=3
    )

    print("\nStarting Fast Training Pipeline...")
    for epoch in range(1, 4):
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
        
        if accuracy >= 99.0:
            torch.save(model.state_dict(), 'fast_mnist_99.pth')
            break

if __name__ == '__main__':
    train_csv_path = '../dataset/mnist_train.csv'
    test_csv_path = '../dataset/mnist_train.csv'
    run_fast_mnist_training(train_csv_path, test_csv_path)
    pass
