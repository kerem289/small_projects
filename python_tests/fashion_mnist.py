import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from loss_func.loss1 import *
from my_layers.conv_add import *
from act_func.act1 import *
import matplotlib.pyplot as plt
from torchvision import transforms
from torchinfo import summary
from pyvis.network import Network

"""
after plotting val and train loss, we see that it overfits. dropout improved model accuracy
my own add_conv also improved accuracy and smoothened the val loss curve
"""


def visualize_classifier_graph(model, threshold=0.15, output_html="classifier_neurons.html"):
    """
    Draws every neuron in stride_conv.classifier (180 -> 80 -> 10)
    and shows connections with |weight| > threshold.
    """
    # Extract linear layers from self.classifier
    # classifier indices: [3] is Linear(180, 80), [5] is Linear(80, 10)
    fc1_w = model.classifier[3].weight.detach().cpu().numpy()  # shape: (80, 180)
    fc2_w = model.classifier[5].weight.detach().cpu().numpy()  # shape: (10, 80)

    net = Network(height="900px", width="100%", bgcolor="#111111", font_color="white", directed=True)
    net.toggle_physics(False)  # Keep layers neatly aligned vertically

    # Add nodes with fixed x, y positions per layer
    for i in range(180):
        net.add_node(f"in_{i}", label=f"In {i}", x=0, y=i * 15, size=6, color="#4fc3f7")
    for j in range(80):
        net.add_node(f"hid_{j}", label=f"H {j}", x=600, y=j * 33, size=10, color="#ffb74d")
    for k in range(10):
        net.add_node(f"out_{k}", label=f"Class {k}", x=1200, y=k * 250 + 200, size=18, color="#81c784")

    # Add edges for FC1 (180 -> 80)
    for j in range(80):
        for i in range(180):
            w = float(fc1_w[j, i])
            if abs(w) >= threshold:
                color = "#00e676" if w > 0 else "#ff5252"  # Green = positive, Red = negative
                net.add_edge(f"in_{i}", f"hid_{j}", value=abs(w), color=color,
                             title=f"in_{i} → hid_{j} | weight: {w:.4f}")

    # Add edges for FC2 (80 -> 10)
    for k in range(10):
        for j in range(80):
            w = float(fc2_w[k, j])
            if abs(w) >= threshold:
                color = "#00e676" if w > 0 else "#ff5252"
                net.add_edge(f"hid_{j}", f"out_{k}", value=abs(w), color=color,
                             title=f"hid_{j} → Class {k} | weight: {w:.4f}")

    net.write_html(output_html)
    print(f"Saved interactive graph to {output_html} (open in Firefox/Chrome)")

# python3 -m python_tests.fashion_mnist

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

# (in - kernel + 2 * padding) / stride + 1
class extended_conv(nn.Module):
    def __init__(self):
        super().__init__()

        self.skip1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=1, stride=4, bias=False),
            nn.BatchNorm2d(32)
        )

        self.conv1 = nn.Sequential(
            conv_add([2,2,4,4,7,7], 1), # smoothens validation loss and has less bumps
            nn.Conv2d(1, 16, kernel_size=3, padding=1), # Out: 16 x 28 x 28
            nn.BatchNorm2d(16),
            cosa(),
            nn.Dropout2d(0.2),
            nn.MaxPool2d(2,2), # Out: 16 x 14 x 14
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            cosa(),
            nn.Dropout2d(0.2),
            nn.MaxPool2d(2,2), # Out: 32 x 7 x 7
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # Out: 32 x 7 x 7
            nn.BatchNorm2d(64),
            cosa(),
            nn.Dropout2d(0.2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 64 * 2 * 2),
            nn.ReLU(),
            #nn.Linear(64 * 2 * 2, 128),
            #nn.ReLU(),
            nn.Linear(64 * 2 * 2, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        # x = x  + x_skip1 # did not change anything in terms of loss
        x = self.conv3(x)
        x = self.classifier(x)
        return x

class stride_conv(nn.Module): # works pretty good, first time seeing above 95% accuracy
    """
    516,050 parameters
    THESE ARE TRUE FOR A SPECIFIC MODEL THAT WAS CHANGED LATER FOR A BETTER ONE
    no cosa + 2 rescale -> 94.6% (less overfitting, good model)
    no cosa + 0 rescale -> 94.7% (less overfitting, good model)
    cosa + LeakyRelu + 0 rescale -> 94.8%  (caused overfitting, better model though)
    cosa + relu + 2 rescale -> 94.7% (less overfitting, good model)


    !!! this is important
    !!! setting groups = 2 on one conv layer greatly increased accuracy and decreased overfitting
    !!! current one is the best one I have prduced (spent 3 days experimenting with various models)
    """
    def __init__(self):
        super().__init__()
        # input: 1 x 28 x 28
        """
        self.rescale = nn.Sequential(
            conv_add([4,4,7,7,2,7,7,2], 1)
        )
        """
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=1), # Out: 32 x 28 x 28
            nn.BatchNorm2d(32),
            #nn.ReLU(),
            cosa(),
            nn.MaxPool2d(2,2), # Out: 32 x 14 x 14
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, padding=1, stride=2), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            #nn.ReLU(),
            cosa(),
        )
        """
        self.rescale2 = nn.Sequential(
            conv_add([2,2,7,7,2,7,7,2], 32)
        )
        """
        self.feature11 = nn.Sequential(
            nn.AvgPool2d(2,2), # Out: 32 x 7 x 7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1), # Out: 64 x 7 x 7
            nn.BatchNorm2d(64),
            #nn.ReLU(),
            cosa(),
            #nn.Dropout2d(0.2)
        )

        self.feature12 = nn.Sequential(
            nn.MaxPool2d(2,2), # Out: 32 x 7 x 7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1), # Out: 64 x 7 x 7
            nn.BatchNorm2d(64),
            #nn.ReLU(),
            cosa(),
            #nn.Dropout2d(0.2)
        )

        self.feature13 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, padding=1, stride=2), # 64 x 7 x 7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            #nn.Dropout2d(0.2)
        )

        self.feature2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1), # Out: 128 x 7 x 7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, stride=1, groups=2), # 64 x 7 x 7
            nn.BatchNorm2d(64)
        )

        self.last_conv = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1, bias=False), # 128 x 7 x 7
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.Dropout2d(0.2),
            nn.Conv2d(128, 180, kernel_size=3, padding=1, stride=1), # Out: 128 x 7 x 7
            nn.LeakyReLU(),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(180, 80),
            nn.LeakyReLU(),
            nn.Linear(80, 10)
        )

        """
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        """
        self.relu = nn.ReLU()

    def forward(self, x):
        #x = self.rescale(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x = x1 + x2
        #x = self.rescale2(x)
        x11 = self.feature11(x)
        x22 = self.feature12(x)
        x33 = self.feature13(x)
        x = x11 + x22 + x33
        x = self.relu(self.feature2(x) + x)
        x = self.last_conv(x)
        x = self.classifier(x)
        return x


class extra_conv(nn.Module):
    def __init__(self):
        super().__init__()
        # input: 1 x 28 x 28
        self.rescale = nn.Sequential(
            conv_add([2,2,4,4,7,7], 1)
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, stride=1), # Out: 32 x 28 x 28
            nn.BatchNorm2d(32),
            cosa(),
            #nn.Dropout2d(0.2),
            nn.MaxPool2d(2,2), # Out: 32 x 14 x 14
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, padding=1, stride=2), # Out: 32 x 14 x 14
            nn.BatchNorm2d(32),
            cosa(),
            #nn.Dropout2d(0.2),
            # nn.MaxPool2d(2,2), # Out: 32 x 7 x 7
        )

        self.rescale2 = nn.Sequential(
            conv_add([2,2,7,7], 32)
        )

        self.feature11 = nn.Sequential(
            nn.AvgPool2d(2,2), # Out: 32 x 7 x 7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1), # Out: 64 x 7 x 7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.2)
        )

        self.feature12 = nn.Sequential(
            nn.MaxPool2d(2,2), # Out: 32 x 7 x 7
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1), # Out: 64 x 7 x 7
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout2d(0.2)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # Out: 64 x m x m  this solves the memorization issue
            nn.Flatten(),            # Out: 64 * m * m
            # nn.Dropout(0.2),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.rescale(x)
        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x = x1 + x2
        x = self.rescale2(x)
        x11 = self.feature11(x)
        x22 = self.feature12(x)
        x = x11 + x22
        
        x = self.classifier(x)
        return x


def test(train_path, test_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.2)),
    ])

    train_dataset = dataset(train_path, transform=train_transform)
    test_dataset = dataset(test_path)

    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True,num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False, num_workers=0)

    #model_only_conv = only_conv().to(device)
    #model_extended_conv = extended_conv().to(device)
    model_different_stride = stride_conv().to(device)
    #model_extra_conv = extra_conv().to(device)
    model = model_different_stride
    
    criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    total_epochs = 125
    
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

    for epoch in range(1, total_epochs+1):
        xpoints.append(epoch)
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
                loss = criterion(outputs, labels)
                running_validation_loss += loss.detach() * images.size(0)
                
        accuracy = 100 * correct / total
        e_l = running_validation_loss.item() / len(test_dataset)
        validation_loss_points.append(e_l)
        print(f"Epoch [{epoch}/{total_epochs}] | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")

        if accuracy > 95:
            torch.save(model.state_dict(), "model_weights.pth")
            break
    
    #torch.save(model.state_dict(), "model_weights.pth")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    dummy_input = torch.randn(1, 1, 28, 28, device=device)  # match your model's input shape
    torch.onnx.export(model, dummy_input, "model.onnx")
    # netron model.onnx
    # then open http://localhost:8080

    summary(model, input_size=(1, 1, 28, 28))

    # model.load_state_dict(torch.load("model.pth", weights_only=True))

    plt.plot(xpoints, training_loss_points, color='green')
    plt.plot(xpoints, validation_loss_points, color='blue')
    plt.savefig("loss_plot.png", dpi=300, bbox_inches="tight")
    plt.show()


    visualize_classifier_graph(model)


if __name__ == '__main__':
    train_csv_path = 'dataset/fashion-mnist_train.csv'
    test_csv_path = 'dataset/fashion-mnist_test.csv'
    test(train_csv_path, test_csv_path)