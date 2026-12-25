import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from loss_func.loss1 import *
from my_layers.conv_add import *
from act_func.act1 import *
import matplotlib.pyplot as plt
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import math
from my_layers.split_conv import *
from torchvision.transforms import v2 as transforms
import kornia.augmentation as K
from functools import partial
from my_layers.res_block import *
from my_layers.inference import *
from torchinfo import summary
import os


# block = ResBlock(64, 64, act_func=partial(nn.ReLU, inplace=True))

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

class cnn_model(nn.Module):  # OVERFITTING FINAL BOSS 89% accuracy
    def __init__(self):
        super().__init__()

        """
        test 0.63 loss
        overfits
        do more resnet and other layers (improve conv0 or after it)
        """

        self.conv0 = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1, stride=1, bias=False), # Out: 8 x 32 x 32
            nn.BatchNorm2d(8),
            nn.ReLU()
        )

        self.res0 = nn.Sequential(
            res_block(8, 8, act_func=partial(nn.ReLU, inplace=True)), # Out: 8 x 32 x 32
        )

        self.conv11 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1, stride=1, bias=False), # Out: 16 x 32 x 32
            nn.BatchNorm2d(16),
            #cosa(),
            nn.ReLU(),
            nn.MaxPool2d(2,2) # Out: 32 x 16 x 16
        )

        self.conv12 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=4, padding=1, stride=2, bias=False), # Out: 16 x 16 x 16
            nn.BatchNorm2d(16),
            #cosa()
            nn.ReLU()
        )

        self.conv13 = nn.Sequential(
            nn.Conv2d(8, 16, kernel_size=3, padding=1, stride=2, bias=False), # Out: 16 x 16 x 16
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        self.res2 = nn.Sequential(
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)) # Out: 16 x 16 x 16
        )

        self.conv21 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=5, padding=0, stride=1, bias=False), # Out: 32 x 12 x 12
            nn.BatchNorm2d(32),
            #cosa(),
            nn.ReLU(),
            # conv_add([2,2,3,3], 32), # for rescaling
        )

        self.conv22 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=3, padding=0, stride=1, bias=False), # 24 x 12 x 12
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=0, stride=1, bias=False), # 32 x 12 x 12
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.conv23 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=4, padding=1, stride=1, bias=False), # Out: 24 x 15 x 15
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=4, padding=0, stride=1, bias=False), # Out: 32 x 12 x 12
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        self.conv3 = nn.Sequential(
            res_block(32, 32, act_func=partial(nn.ReLU, inplace=True)) # 32 x 12 x 12
        )

        self.conv41 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=4, padding=1, stride=2, bias=False), # Out: 128 x 6 x 6
            nn.BatchNorm2d(64),
            #nn.LeakyReLU()
            nn.ReLU(),
        )

        self.conv42 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1, bias=False), # Out: 128 x 12 x 12
            nn.BatchNorm2d(64),
            #nn.LeakyReLU(),
            nn.ReLU(),
            nn.MaxPool2d(2,2), # Out: 128 x 6 x 6
        )

        self.conv5 = nn.Sequential(
            res_block(64, 64, act_func=partial(nn.ReLU, inplace=True)), # 64 x 6 x 6
            nn.Dropout2d(0.2),
            res_block(64, 64, act_func=partial(nn.ReLU, inplace=True)) # 64 x 6 x 6
        )

        self.conv6 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1, bias=False), # Out: 128 x 6 x 6
            #nn.LeakyReLU()
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, stride=1, bias=False), # 128 x 6 x 6
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=1), # Out: 256 x 6 x 6
            nn.ReLU()
        )

        """
        self.conv6 = nn.Sequential(
            nn.Dropout2d(0.3),
            nn.Conv2d(128, 90, kernel_size=3, padding=1, stride=1, groups=2, bias=False), # Out: 92 x 6 x 6
            nn.BatchNorm2d(90),
            nn.LeakyReLU(),
            nn.Conv2d(90, 180, kernel_size=3, padding=1, stride=1), # Out: 180 x 6 x 6
            nn.LeakyReLU(),
        )
        """

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # Out: 256 x 1 x 1
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

        self.leakyRelu = nn.LeakyReLU()
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv0(x)
        x = self.res0(x)
        x01 = self.conv11(x)
        x02 = self.conv12(x)
        x03 = self.conv13(x)
        x = x01 + x02 + x03 # Feature extraction
        x = self.res2(x)
        x = self.conv21(x) + self.conv22(x) + self.conv23(x) # conv layer
        x = self.relu(x + self.conv3(x)) # ResNet
        x1 = self.conv41(x)
        x2 = self.conv42(x)
        x = x1 + x2 # Feature extraction
        x = self.conv5(x) # ResNet
        x = self.conv6(x) # conv
        x = self.classifier(x) # classifier
        return x

class res_network(nn.Module): # 92.5% accuracy
    def __init__(self):
        super().__init__()
        # 3 x 32 x 32

        self.network = nn.Sequential(
            infer_block(3, 8, act_func=partial(nn.ReLU, inplace=True), include_res=False),
            #res_block(3, 8, act_func=partial(nn.ReLU, inplace=True)),
            res_block(8, 16, act_func=partial(nn.ReLU, inplace=True)), # 16 x 32 x 32
            nn.MaxPool2d(2,2),
            conv_add([4,4,2,2], 16), # just for rescaling data
            res_block(16, 32, act_func=partial(nn.ReLU, inplace=True)), # 32 x 16 x 16
            res_block(32, 64, act_func=partial(nn.ReLU, inplace=True)), # 64 x 16 x 16
            nn.Dropout2d(0.2),
            nn.MaxPool2d(2,2), # 64 x 8 x 8
            res_block(64, 128, act_func=partial(nn.ReLU, inplace=True)),
            nn.Dropout2d(0.2),
            res_block(128, 256, act_func=partial(nn.ReLU, inplace=True)), # 256 x 8 x 8
            #nn.MaxPool2d(2,2), # 256 x 4 x 4
            #res_block(256, 512, act_func=partial(nn.ReLU, inplace=True))
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # 512
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )


    def forward(self, x):
        x = self.network(x)
        x = self.classifier(x)
        return x

def test():

    """
    changed optimizer
    added random crop
    moved dropout deeper into network
    added scaling after maxpool
    centered around 0
    accuracy on 80 epochs went up from 90% to 91.5% and fixed overfitting issue
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)


    #pack_dataset("dataset/cifar10/cifar10/train", "dataset/cifar10_train.pt")
    #pack_dataset("dataset/cifar10/cifar10/test", "dataset/cifar10_test.pt")

    train_data = torch.load("dataset/cifar10_train.pt", weights_only=True)
    train_images = train_data["images"].to(device)
    train_labels = train_data["labels"].to(device)
    test_data = torch.load("dataset/cifar10_test.pt", weights_only=True)
    test_images = test_data["images"].to("cuda")
    test_labels = test_data["labels"].to("cuda")

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
    
    train_transform = nn.Sequential(
        K.RandomCrop((32, 32), padding=4, padding_mode="reflect"),
        K.RandomHorizontalFlip(p=0.5),
        K.RandomErasing(p=0.5, scale=(0.02, 0.2), value=0.0),  # 0.0 is now neutral gray
    ).to(device)
    # load into gpu
    

    total_epochs = 210
    batch_size = 128

    num_train = train_images.size(0)
    num_test = test_images.size(0)
    # cnn_model().to(device)
    model = res_network().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=total_epochs * math.ceil(num_train / batch_size)
    )

    xpoints = []
    training_loss_points = []
    validation_loss_points = []
    print("\nStarting Training")

    checkpoint_path = "trained_models/cifar10_checkpoint.pth"
    start_epoch = 0
    resume = False

    if resume and os.path.exists(checkpoint_path):
        print(f"Resuming from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        start_epoch = checkpoint["epoch"]
        xpoints = checkpoint["xpoints"]
        training_loss_points = checkpoint["training_loss_points"]
        validation_loss_points = checkpoint["validation_loss_points"]
    else:
        print("\nStarting Training from scratch")

    # load model
    # model.load_state_dict(torch.load("trained_models/cifar10.pth", map_location=device, weights_only=True))

    for epoch in range(start_epoch, total_epochs):
        xpoints.append(epoch)
        model.train()
        running_loss = 0.0
        perm = torch.randperm(num_train, device=device)

        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            # images = train_images.float() / 255.0
            images = (train_images[idx].float() / 255.0 - mean) / std # center around 0
            #images = torch.stack([train_transform(img) for img in images])  # transformation
            images = train_transform(images)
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
                images = (test_images[i : i + batch_size].float() / 255.0 - mean) / std
                # images = test_images[i : i + batch_size].float() / 255.0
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


    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    #summary(model, input_size=(1, 3, 32, 32))

    checkpoint = {
        "epoch": epoch + 1,  # Next epoch to start from
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "xpoints": xpoints,
        "training_loss_points": training_loss_points,
        "validation_loss_points": validation_loss_points,
    }
    torch.save(checkpoint, "trained_models/cifar10_checkpoint.pth")
    
    plt.plot(xpoints, training_loss_points, color='green')
    plt.plot(xpoints, validation_loss_points, color='blue')
    plt.savefig("loss_plot.png", dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":

    test()