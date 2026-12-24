import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from loss_func.loss1 import *
from my_layers.conv_add import *
from act_func.act1 import *
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import math
from my_layers.split_conv import *

def pack_dataset(root_dir, out_path):

    transform = transforms.PILToTensor()
    dataset = ImageFolder(root=root_dir, transform=transform)

    images = torch.empty((len(dataset), 3, 32, 32), dtype=torch.uint8)
    labels = torch.empty(len(dataset), dtype=torch.long)

    for i, (img, label) in enumerate(tqdm(dataset)):
        images[i] = img
        labels[i] = label

    perm = torch.randperm(len(labels))
    images = images[perm]
    labels = labels[perm]

    torch.save({"images": images, "labels": labels, "classes": dataset.classes}, out_path)

class cnn_model(nn.Module):  # OVERFITTING FINAL BOSS
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, stride=1, bias=False), # Out: 32 x 32 x 32
            nn.BatchNorm2d(32),
            cosa(),
            nn.MaxPool2d(2,2) # Out: 32 x 16 x 16
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=5, padding=0, stride=1, bias=False), # Out: 32 x 12 x 12
            nn.BatchNorm2d(64),
            cosa(),
            conv_add([2,2,3,3], 64), # for rescaling
        )

        self.conv3 = nn.Sequential(
            SplitConvBlock(64, 64), # Out: 32 x 12 x 12
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(64)
        )

        self.conv41 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, padding=1, stride=2, bias=False), # Out: 128 x 6 x 6
            nn.BatchNorm2d(128),
            nn.LeakyReLU()
        )

        self.conv42 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1, bias=False), # Out: 128 x 12 x 12
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.MaxPool2d(2,2), # Out: 128 x 6 x 6
        )

        self.conv5 = nn.Sequential(
            nn.Conv2d(128, 90, kernel_size=3, padding=1, stride=1, groups=2, bias=False), # Out: 92 x 6 x 6
            nn.BatchNorm2d(90),
            nn.LeakyReLU(),
            nn.Conv2d(90, 180, kernel_size=3, padding=1, stride=1, groups=2), # Out: 180 x 6 x 6
            nn.LeakyReLU(),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # Out: 180 x 1 x 1
            nn.Flatten(),
            nn.Linear(180, 80),
            nn.LeakyReLU(),
            nn.Linear(80, 10)
        )

        self.leakyRelu = nn.LeakyReLU()


    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.leakyRelu(x + self.conv3(x))
        x1 = self.conv41(x)
        x2 = self.conv42(x)
        x = x1 + x2
        x = self.conv5(x)
        x = self.classifier(x)
        return x

def test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)


    #pack_dataset("dataset/cifar10/cifar10/train", "dataset/cifar10_train.pt")
    #pack_dataset("dataset/cifar10/cifar10/test", "dataset/cifar10_test.pt")

    train_data = torch.load("dataset/cifar10_train.pt", weights_only=True)
    train_images = train_data["images"].to("cuda")
    train_labels = train_data["labels"].to("cuda")
    test_data = torch.load("dataset/cifar10_test.pt", weights_only=True)
    test_images = test_data["images"].to("cuda")
    test_labels = test_data["labels"].to("cuda")

    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.RandomErasing(p=0.4, scale=(0.02, 0.2)),
    ])
    # load into gpu

    total_epochs = 50
    batch_size = 256

    num_train = train_images.size(0)
    num_test = test_images.size(0)

    model = cnn_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=3e-3,
        steps_per_epoch=math.ceil(num_train / batch_size), 
        epochs=total_epochs
    )

    xpoints = []
    training_loss_points = []
    validation_loss_points = []
    print("\nStarting Training")


    for epoch in range(total_epochs):
        xpoints.append(epoch)
        model.train()
        running_loss = 0.0
        perm = torch.randperm(num_train, device=device)
        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            images = train_images[idx].float() / 255.0
            images = torch.stack([train_transform(img) for img in images])  # transformation
            labels = train_labels[idx]

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.detach() * images.size(0)

        epoch_loss = running_loss.item() / len(train_labels)
        training_loss_points.append(epoch_loss)

        model.eval()
        correct = 0
        total = 0
        running_validation_loss = 0.0
        with torch.no_grad():
            for i in range(0, num_test, batch_size):
                images = test_images[i : i + batch_size].float() / 255.0
                labels = test_labels[i : i + batch_size]
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_validation_loss += loss.detach() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        e_l = running_validation_loss.item() / len(test_labels)
        validation_loss_points.append(e_l)
        print(f"Epoch [{epoch}/{total_epochs}] | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")


    plt.plot(xpoints, training_loss_points, color='green')
    plt.plot(xpoints, validation_loss_points, color='blue')
    plt.savefig("loss_plot.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":

    test()