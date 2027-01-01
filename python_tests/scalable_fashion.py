import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from my_layers.scalable import *
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from torchvision import transforms
from loss_func.loss1 import *
import matplotlib.pyplot as plt
from my_layers.inference import *


class FastDataset:
    def __init__(self, csv_file, device):
        df = pd.read_csv(csv_file)
        labels = df.iloc[:, 0].values.astype(np.int64)
        images = df.iloc[:, 1:].values.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

        # Move to GPU once at startup (~188 MB for train, ~31 MB for test)
        self.images = torch.from_numpy(images).to(device)
        self.labels = torch.from_numpy(labels).to(device)

    def __len__(self):
        return len(self.labels)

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

class scalable_mnist(nn.Module):
    def __init__(self, deploy=False):
        super().__init__()
        self.wait_until = 5
        
        self.max_epochs = 88
        self.train_until = 80
        # (self.train_until - self.wait_until) * 0.33

        """
        ! 10 thousand parameter + 91% accuracy
        self.conv1 = scalable_conv(1, 8, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        self.conv2 = scalable_conv(8, 16, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        self.conv3 = scalable_conv(16, 16, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        self.conv4 = scalable_conv(16, 8, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        """

        self.conv1 = fuse_infer_block(1, 4, deploy=deploy)
        self.conv2 = fuse_infer_block(4, 8, deploy=deploy)
        self.conv3 = scalable_conv(8, 40, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        self.conv4 = scalable_conv(40, 40, self.wait_until, self.train_until, self.max_epochs, deploy=deploy)
        self.conv5 = fuse_infer_block(40, 8, deploy=deploy)

        """
        self.conv1 = fuse_infer_block(1, 4, deploy=deploy)
        self.conv2 = fuse_infer_block(4, 8, deploy=deploy)
        self.conv3 = fuse_infer_block(8, 12, deploy=deploy)
        self.conv4 = fuse_infer_block(12, 9, deploy=deploy)
        self.conv5 = fuse_infer_block(9, 8, deploy=deploy)
        """
        self.classifier = nn.Sequential(
            nn.Flatten(),
            #nn.Dropout(0.1),
            nn.Linear(392, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = F.max_pool2d(x, 2, 2)
        x = self.conv2(x)
        x = F.max_pool2d(x, 2, 2)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.classifier(x)
        return x

def test(train_path, test_path):

    """
    learning rate
    dropout
    weight decay
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.18)),
    ])

    train_dataset = dataset(train_path, transform=train_transform)
    test_dataset = dataset(test_path)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True,num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)
    model = scalable_mnist().to(device)
    base_criterion = nn.CrossEntropyLoss()
    criterion = MinimizeLayers(base_criterion)
    gate_params = [p for n, p in model.named_parameters() if n.endswith(".c")]
    other_params = [p for n, p in model.named_parameters() if not n.endswith(".c")] # do not zero out gate weights
    optimizer = optim.AdamW([ # !! do not pull down gate parameters
        {"params": other_params, "weight_decay": 8e-3},
        {"params": gate_params, "weight_decay": 0.0},
    ], lr=3e-3)
    total_epochs = model.max_epochs
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=3e-3,
        steps_per_epoch=len(train_loader), 
        epochs=total_epochs
    )
    xpoints = []
    training_loss_points = []
    validation_loss_points = []
    print("\nStarting Training")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    for epoch in range(1, total_epochs+1):
        xpoints.append(epoch)
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels, model, epoch)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.detach() * images.size(0)

        epoch_loss = running_loss.item() / len(train_dataset)
        training_loss_points.append(epoch_loss)

        model.eval()
        correct = 0
        total = 0
        running_validation_loss = 0.0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                loss = criterion(outputs, labels, model, epoch)
                running_validation_loss += loss.detach() * images.size(0)

        accuracy = 100 * correct / total
        e_l = running_validation_loss.item() / len(test_dataset)
        validation_loss_points.append(e_l)
        print(f"Epoch [{epoch}/{total_epochs}] | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")
        for m in model.modules():
            if isinstance(m, scalable_conv):
                m.step_epoch()

    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(make_hook(name)))
    """

    model.eval()
    for m in model.modules():
        if isinstance(m, scalable_conv):
            m.get_equivalent()
            m.lock_attention()

    for m in model.modules():
        if isinstance(m, fuse_infer_block):
            m.get_equivalent()

    torch.save(model.state_dict(), "fashion_mnist.pth")

    """
    print(model.conv3.c)
    print()
    print(model.conv3.current_attention)
    print()
    print(model.conv3.active_layers)
    """
    plt.figure()
    plt.plot(xpoints, training_loss_points, color="green", label="Train Loss")
    plt.plot(xpoints, validation_loss_points, color="blue", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("trained_models/lp.png", dpi=300, bbox_inches="tight")
    plt.close()


    

def run_val(model, device, test_csv_path):

    test_dataset = dataset(test_csv_path)

    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)
    criterion = nn.CrossEntropyLoss()

    for m in model.modules():
        if isinstance(m, scalable_conv):
            print(m.active_layers.squeeze())
            print()

    model.eval()
    #print(model.conv4.active_layers)

    # print(model.conv1.active_layers)

    print("\nStarting evaluation...")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    for epoch in range(1, 2):
        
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
    test_csv_path = 'dataset/fashion-mnist_test.csv'


    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = scalable_mnist(deploy=True).to(device)
    model.load_state_dict(torch.load("fashion_mnist.pth", weights_only=True))
    model.eval()
    run_val(model, device, test_csv_path)
    exit(0)
    """
    
    train_csv_path = 'dataset/fashion-mnist_train.csv'
    
    test(train_csv_path, test_csv_path)
