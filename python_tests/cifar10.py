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
from pruning.internet_example import *
from pruning.structured_pruning import *
from analyze.visualize_layers import *
import os

# nvidia-smi -q -d POWER
# python3 -u -m python_tests.cifar10

# 180.189.55.38 49736

# vastai upload: scp -P <SSH_PORT> ./dataset/cifar10_test.pt root@<SSH_IP>:/workspace/
# vastai download: scp -P <PORT> root@<IP>:/workspace/model.pth ./
# ssh root@SSH_HOST -p SSH_PORT

# upload: tnr scp ./local_file.txt <instance_id>:~/remote_path/
# download: tnr scp <instance_id>:~/remote_file.txt ./local_path/

# block = ResBlock(64, 64, act_func=partial(nn.ReLU, inplace=True))

# scp -P PORT root@IP:/workspace/small_projects/loss_plot.png ./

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

class advanced_res(nn.Module): # 95.6 - 95.7% accurarcy 2M parameters
    def __init__(self):
        super().__init__()
        # 3 x 32 x 32

        self.network = nn.Sequential(
            conv_add([4,4,2,2], 3), # just for rescaling
            #conv_block(3, 4, kernel_s=3),
            fuse_infer_block(3, 4),

            res_block(4, 64),

            res_block(64, 64),
            res_block(64, 64),
            res_block(64, 64),

            nn.MaxPool2d(2,2),

            res_block(64, 64),
            res_block(64, 64, drop_rate=0.2),
            res_block(64, 128),

            small_res(128, 64, 128),
            small_res(128, 64, 128),

            nn.MaxPool2d(2,2), # 64 x 8 x 8
            
            small_res(128, 64, 128),
            small_res(128, 64, 128),

            res_block(128, 256),

            small_res(256, 64, 256),
            small_res(256, 64, 256) # adding this does not improve the model
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # B C 1 1
            #PerPixelChannelMix(256, 8, 8, False), # B 1 H W = B x 1 x 8 x 8
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )


    def forward(self, x):
        x = self.network(x)
        x = self.classifier(x)
        return x

class diff_res(nn.Module): # 94.8% accuracy, faster training + faster inference + 1.3M parameters
    def __init__(self, deploy=False):
        super().__init__()
        self.rescale = conv_add([2,2,4,4], 3)
        self.conv1 = fuse_infer_block(3, 64, deploy=deploy)
        self.conv2 = fuse_infer_block(64, 64, deploy=deploy)
        self.conv3 = fuse_infer_block(64, 64, deploy=deploy)
        self.conv4 = fuse_infer_block(64, 128, deploy=deploy)
        self.conv5 = fuse_infer_block(128, 128, deploy=deploy)
        self.conv6 = fuse_infer_block(128, 128, deploy=deploy)
        self.conv7 = fuse_infer_block(128, 256, deploy=deploy)
        self.conv8 = fuse_infer_block(256, 256, deploy=deploy)

        self.dropout = nn.Dropout2d(0.2)
        self.maxpool = nn.MaxPool2d(2,2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # B x C x 1 x 1
            #PerPixelChannelMix(256, 8, 8, False),  # B x 1 x 8 x 8
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.rescale(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.dropout(x)
        x = self.conv6(x)
        x = self.maxpool(x)
        x = self.conv7(x)
        x = self.conv8(x)
        x = self.classifier(x)
        return x


class diff_res_wobatch(nn.Module): # 94.8% accuracy, faster training + faster inference + 1.3M parameters
    def __init__(self, deploy=False):
        super().__init__()
        self.rescale = conv_add([2,2,4,4], 3)
        self.conv1 = fuse_infer_block(3, 64, deploy=deploy)
        self.conv2 = fuse_infer_block(64, 64, deploy=deploy)
        self.conv3 = fuse_infer_block(64, 64, deploy=deploy)
        self.conv4 = fuse_infer_block(64, 128, deploy=deploy)
        self.conv5 = fuse_infer_block(128, 128, deploy=deploy)
        self.conv6 = fuse_infer_block(128, 128, deploy=deploy)
        self.conv7 = fuse_infer_block(128, 256, deploy=deploy)
        self.conv8 = nn.Conv2d(256, 256, kernel_size=3, padding=1, stride=1)

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout2d(0.2)
        self.maxpool = nn.MaxPool2d(2,2)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),  # B x C x 1 x 1
            #PerPixelChannelMix(256, 8, 8, False),  # B x 1 x 8 x 8
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        x = self.rescale(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.dropout(x)
        x = self.conv6(x)
        x = self.maxpool(x)
        x = self.conv7(x)
        x = self.activation(self.conv8(x))
        x = self.classifier(x)
        return x

class small_network(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 x 32 x 32

        self.network = nn.Sequential(
            infer_block(3, 4, act_func=partial(nn.ReLU, inplace=True)),
            res_block(4, 4, act_func=partial(nn.ReLU, inplace=True)),
            res_block(4, 4, act_func=partial(nn.ReLU, inplace=True)),

            infer_block(4, 8, act_func=partial(nn.ReLU, inplace=True)),
            res_block(8, 8, act_func=partial(nn.ReLU, inplace=True)),
            res_block(8, 8, act_func=partial(nn.ReLU, inplace=True)),
            res_block(8, 8, act_func=partial(nn.ReLU, inplace=True)),

            nn.MaxPool2d(2,2),
            
            infer_block(8, 16, act_func=partial(nn.ReLU, inplace=True)),
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)),
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)),
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)),
            
            nn.MaxPool2d(2,2), # 64 x 8 x 8
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)),

            infer_block(16, 32, act_func=partial(nn.ReLU, inplace=True)),
            res_block(32, 32, act_func=partial(nn.ReLU, inplace=True)),
            res_block(32, 32, act_func=partial(nn.ReLU, inplace=True)),
            res_block(32, 32, act_func=partial(nn.ReLU, inplace=True)),
            
            infer_block(32, 64, act_func=partial(nn.ReLU, inplace=True)),
            res_block(64, 64, act_func=partial(nn.ReLU, inplace=True)),
            res_block(64, 64, act_func=partial(nn.ReLU, inplace=True)),
            res_block(64, 64, act_func=partial(nn.ReLU, inplace=True)),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # B C 1 1
            #PerPixelChannelMix(256, 8, 8, False), # B 1 H W = B x 1 x 8 x 8
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 10),
        )


    def forward(self, x):
        x = self.network(x)
        x = self.classifier(x)
        return x

class inverse(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 x 32 x 32

        self.network = nn.Sequential(
            conv_block(3, 3, kernel_s=3),
            res_block(3, 4),
            res_block(4, 4),
            res_block(4, 4),

            res_block(4, 8, act_func=partial(nn.ReLU, inplace=True)),
            res_block(8, 8),
            res_block(8, 8),
            res_block(8, 8),

            nn.MaxPool2d(2,2),

            res_block(8, 16, act_func=partial(nn.ReLU, inplace=True)),
            res_block(16, 16),
            res_block(16, 16),
            res_block(16, 16),
            
            nn.MaxPool2d(2,2), # 64 x 8 x 8
            res_block(16, 16, act_func=partial(nn.ReLU, inplace=True)),

            res_block(16, 32, act_func=partial(nn.ReLU, inplace=True)),
            res_block(32, 32),
            res_block(32, 32, drop_rate=0.2),
            res_block(32, 32),

            res_block(32, 64, act_func=partial(nn.ReLU, inplace=True)),
            res_block(64, 64),
            res_block(64, 64, drop_rate=0.2),
            res_block(64, 64),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # B C 1 1
            #PerPixelChannelMix(64, 8, 8, False), # B 1 H W = B x 1 x 8 x 8
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, 10),
        )


    def forward(self, x):
        x = self.network(x)
        x = self.classifier(x)
        return x

class testing(nn.Module):
    def __init__(self):
        super().__init__()
        # 3 x 32 x 32

        self.conv = fuse_infer_block(3, 8)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), # B C 1 1
            #PerPixelChannelMix(64, 8, 8, False), # B 1 H W = B x 1 x 8 x 8
            nn.Flatten(),
            nn.Linear(8, 10),
        )


    def forward(self, x):
        x = self.conv(x)
        x = self.classifier(x)
        return x

def run_validation(model, device, batch_size):
    model.eval()
    correct = 0
    total = 0
    running_validation_loss = 0.0
    val_criterion = nn.CrossEntropyLoss()

    test_data = torch.load("dataset/cifar10_test.pt", weights_only=True)
    test_images = test_data["images"].to(device)
    test_labels = test_data["labels"].to(device)

    num_test = test_images.size(0)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    with torch.no_grad():
        for i in range(0, num_test, batch_size):
            images = (test_images[i : i + batch_size].float() / 255.0 - mean) / std
            #images = test_images[i : i + batch_size].float() / 255.0
            labels = test_labels[i : i + batch_size]
            outputs = model(images)
            loss = val_criterion(outputs, labels)
            running_validation_loss += loss.detach() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    e_l = running_validation_loss.item() / len(test_labels)

    
    print(f"Loss: {e_l:.4f} | Test Accuracy: {accuracy:.2f}%")
    return accuracy

def train_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # pack_dataset("dataset/cifar10/cifar10/train", "dataset/cifar10_train.pt")
    # pack_dataset("dataset/cifar10/cifar10/test", "dataset/cifar10_test.pt")

    train_data = torch.load("dataset/cifar10_train.pt", weights_only=True)
    train_images = train_data["images"].to(device)
    train_labels = train_data["labels"].to(device)


    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
    train_transform = nn.Sequential(
        K.RandomCrop((32, 32), padding=4, padding_mode="reflect"),
        K.RandomHorizontalFlip(p=0.5),
        K.RandomErasing(p=0.5, scale=(0.02, 0.2)),
    ).to(device)
    # milsoft midsoft
    # --- Training & Checkpoint Config ---
    total_epochs = 300
    batch_size = 256
    checkpoint_path = "trained_models/cifar10_checkpoint_wobatch.pth"
    resume = False              # Set True to load checkpoint
    extend_with_linear = False  # Set True if extending past a finished cosine schedule
    finetune_lr = 3e-4          # Starting LR when extending with LinearLR
    save_every = 10             # Save checkpoint every N epochs
    # ------------------------------------

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    num_train = train_images.size(0)
    steps_per_epoch = math.ceil(num_train / batch_size)


    model = diff_res_wobatch().to(device) # !!!!!!! 
    #  (small_network  loss = 0.58,  accuracy = 90%, 434,486 ,    inverse  loss= 0.43, accuracy = 90%, 415,377)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)


    """
    ! this is just bad
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=50 * steps_per_epoch,  # First restart after 50 epochs
        T_mult=2,                  # Next cycles: 100 epochs, 200 epochs, etc.
        eta_min=1e-6               # Optional: minimum LR at the end of each cycle
    )
    """

    optimizer = optim.AdamW(model.parameters(), lr=6e-3, weight_decay=3e-3)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=6e-3,
        steps_per_epoch=steps_per_epoch,
        epochs=total_epochs
    )

    xpoints = []
    training_loss_points = []
    validation_loss_points = []
    lr_points = []
    start_epoch = 0

    if resume and os.path.exists(checkpoint_path):
        print(f"\nResuming from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        xpoints = checkpoint["xpoints"]
        training_loss_points = checkpoint["training_loss_points"]
        validation_loss_points = checkpoint["validation_loss_points"]

        if extend_with_linear:
            # Drop LR to a safe fine-tuning value and decay linearly over remaining epochs
            for param_group in optimizer.param_groups:
                param_group["lr"] = finetune_lr
            remaining_steps = max(1, (total_epochs - start_epoch) * steps_per_epoch)
            scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.01, total_iters=remaining_steps
            )
            print(f"Extending with LinearLR from lr={finetune_lr} for {total_epochs - start_epoch} epochs.")
        else:
            # Restore exact CosineAnnealingLR position
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print(f"Restored CosineAnnealingLR at epoch {start_epoch}, lr={optimizer.param_groups[0]['lr']:.6f}")
    else:
        print("\nStarting Training from scratch")

    def save_checkpoint(next_epoch):
        torch.save({
            "epoch": next_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "xpoints": xpoints,
            "training_loss_points": training_loss_points,
            "validation_loss_points": validation_loss_points,
        }, checkpoint_path)

    last_epoch = start_epoch

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    for epoch in range(start_epoch, total_epochs):
        xpoints.append(epoch)
        model.train()
        running_loss = 0.0
        perm = torch.randperm(num_train, device=device)

        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            images = (train_images[idx].float() / 255.0 - mean) / std
            #images = train_images[idx].float() / 255.0 - mean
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

        current_lr = optimizer.param_groups[0]["lr"]
        lr_points.append(current_lr)
        print(f"Epoch [{epoch + 1}/{total_epochs}] | LR: {current_lr:.6f} | Loss: {epoch_loss:.4f}")

        last_epoch = epoch + 1    

    save_checkpoint(last_epoch)

    model_stats = summary(model, input_size=(1, 3, 32, 32), verbose=0)
    with open("trained_models/cifar10_summary.txt", "w", encoding="utf-8") as f:
        f.write(str(model_stats))

    run_validation(model=model, device=device, batch_size=batch_size)

    plt.figure()
    plt.plot(xpoints, training_loss_points, color="green", label="Train Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("trained_models/lp.png", dpi=300, bbox_inches="tight")
    plt.close()


def test():
    """
    cutout/mixup
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # pack_dataset("dataset/cifar10/cifar10/train", "dataset/cifar10_train.pt")
    # pack_dataset("dataset/cifar10/cifar10/test", "dataset/cifar10_test.pt")

    train_data = torch.load("dataset/cifar10_train.pt", weights_only=True)
    train_images = train_data["images"].to(device)
    train_labels = train_data["labels"].to(device)

    test_data = torch.load("dataset/cifar10_test.pt", weights_only=True)
    test_images = test_data["images"].to(device)
    test_labels = test_data["labels"].to(device)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)
    train_transform = nn.Sequential(
        K.RandomCrop((32, 32), padding=4, padding_mode="reflect"),
        K.RandomHorizontalFlip(p=0.5),
        K.RandomErasing(p=0.5, scale=(0.02, 0.2)),
    ).to(device)
    # milsoft midsoft
    # --- Training & Checkpoint Config ---
    total_epochs = 300
    batch_size = 256
    checkpoint_path = "trained_models/cifar10_checkpoint.pth"
    resume = False              # Set True to load checkpoint
    extend_with_linear = False  # Set True if extending past a finished cosine schedule
    finetune_lr = 3e-4          # Starting LR when extending with LinearLR
    save_every = 10             # Save checkpoint every N epochs
    # ------------------------------------

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    num_train = train_images.size(0)
    num_test = test_images.size(0)
    steps_per_epoch = math.ceil(num_train / batch_size)


    model = diff_res().to(device) # !!!!!!! 
    #  (small_network  loss = 0.58,  accuracy = 90%, 434,486 ,    inverse  loss= 0.43, accuracy = 90%, 415,377)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    val_criterion = nn.CrossEntropyLoss()

    """
    optimizer = optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-3, nesterov=True
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs * steps_per_epoch
    )
    """


    """
    ! this is just bad
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=50 * steps_per_epoch,  # First restart after 50 epochs
        T_mult=2,                  # Next cycles: 100 epochs, 200 epochs, etc.
        eta_min=1e-6               # Optional: minimum LR at the end of each cycle
    )
    """

    optimizer = optim.AdamW(model.parameters(), lr=6e-3, weight_decay=3e-3)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=6e-3,
        steps_per_epoch=steps_per_epoch,
        epochs=total_epochs
    )

    xpoints = []
    training_loss_points = []
    validation_loss_points = []
    lr_points = []
    start_epoch = 0

    if resume and os.path.exists(checkpoint_path):
        print(f"\nResuming from {checkpoint_path}...")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        start_epoch = checkpoint["epoch"]
        xpoints = checkpoint["xpoints"]
        training_loss_points = checkpoint["training_loss_points"]
        validation_loss_points = checkpoint["validation_loss_points"]

        if extend_with_linear:
            # Drop LR to a safe fine-tuning value and decay linearly over remaining epochs
            for param_group in optimizer.param_groups:
                param_group["lr"] = finetune_lr
            remaining_steps = max(1, (total_epochs - start_epoch) * steps_per_epoch)
            scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=1.0, end_factor=0.01, total_iters=remaining_steps
            )
            print(f"Extending with LinearLR from lr={finetune_lr} for {total_epochs - start_epoch} epochs.")
        else:
            # Restore exact CosineAnnealingLR position
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print(f"Restored CosineAnnealingLR at epoch {start_epoch}, lr={optimizer.param_groups[0]['lr']:.6f}")
    else:
        print("\nStarting Training from scratch")

    def save_checkpoint(next_epoch):
        torch.save({
            "epoch": next_epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "xpoints": xpoints,
            "training_loss_points": training_loss_points,
            "validation_loss_points": validation_loss_points,
        }, checkpoint_path)

    last_epoch = start_epoch

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    for epoch in range(start_epoch, total_epochs):
        xpoints.append(epoch)
        model.train()
        running_loss = 0.0
        perm = torch.randperm(num_train, device=device)

        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            images = (train_images[idx].float() / 255.0 - mean) / std
            #images = train_images[idx].float() / 255.0 - mean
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
                #images = test_images[i : i + batch_size].float() / 255.0
                labels = test_labels[i : i + batch_size]
                outputs = model(images)
                loss = val_criterion(outputs, labels)
                running_validation_loss += loss.detach() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        e_l = running_validation_loss.item() / len(test_labels)
        validation_loss_points.append(e_l)
        current_lr = optimizer.param_groups[0]["lr"]
        lr_points.append(current_lr)
        print(f"Epoch [{epoch + 1}/{total_epochs}] | LR: {current_lr:.6f} | Loss: {epoch_loss:.4f} | Test Accuracy: {accuracy:.2f}%")

        last_epoch = epoch + 1
        #if last_epoch % save_every == 0:
        #    save_checkpoint(last_epoch)

    

    save_checkpoint(last_epoch)

    model_stats = summary(model, input_size=(1, 3, 32, 32), verbose=0)
    with open("trained_models/cifar10_summary.txt", "w", encoding="utf-8") as f:
        f.write(str(model_stats))

    plt.figure()
    plt.plot(xpoints, training_loss_points, color="green", label="Train Loss")
    plt.plot(xpoints, validation_loss_points, color="blue", label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("trained_models/lp.png", dpi=300, bbox_inches="tight")
    plt.close()


def eval_load():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    test_data = torch.load("dataset/cifar10_test.pt", weights_only=True)
    test_images = test_data["images"].to(device)
    test_labels = test_data["labels"].to(device)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    batch_size = 256
    checkpoint_path = "trained_models/cifar10_wobatch.pth"

    num_test = test_images.size(0)

    model = diff_res_wobatch(deploy=True).to(device) # !!!!!!!
    val_criterion = nn.CrossEntropyLoss()

    print(f"\nResuming from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    #model.load_state_dict(checkpoint["model_state_dict"])
    model.load_state_dict(checkpoint)
    
    for epoch in range(0, 2):
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                # model.conv1.get_equivalent()
                for i in range(0, num_test, batch_size):
                    images = (test_images[i : i + batch_size].float() / 255.0 - mean) / std
                    labels = test_labels[i : i + batch_size]
                    outputs = model(images)
                    loss = val_criterion(outputs, labels)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
    
            accuracy = 100 * correct / total
            
            print(f"Test Accuracy: {accuracy:.2f}%")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    summary(model, input_size=(1, 3, 32, 32))

    # torch.save(model.state_dict(), "cifar10_wobatch.pt")

def fine_tune(model, total_epochs=3, finetune_lr=1e-4, batch_size=256, validate=True):
    """
    Fine-tunes the in-memory pruned model without overwriting it from disk.
    Because a fresh AdamW optimizer is created here, momentum buffers for
    newly pruned channels start cleanly at 0.0!
    """
    num_train = train_images.size(0)
    steps_per_epoch = math.ceil(num_train / batch_size)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Fresh optimizer guarantees zero momentum for newly pruned channels
    optimizer = optim.AdamW(model.parameters(), lr=finetune_lr, weight_decay=3e-5)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=finetune_lr,
        steps_per_epoch=steps_per_epoch,
        epochs=total_epochs
    )

    for epoch in range(total_epochs):
        model.train()
        running_loss = 0.0
        perm = torch.randperm(num_train, device=device)

        for i in range(0, num_train, batch_size):
            idx = perm[i : i + batch_size]
            images = (train_images[idx].float() / 255.0 - mean) / std
            images = train_transform(images)
            labels = train_labels[idx]

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Our registered hooks automatically zero out gradients of pruned channels here!
            loss.backward()

            optimizer.step()
            scheduler.step()
            running_loss += loss.detach() * images.size(0)

        epoch_loss = running_loss.item() / num_train
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"      Epoch [{epoch + 1}/{total_epochs}] | LR: {current_lr:.6f} | Loss: {epoch_loss:.4f}")

    if validate:
        run_validation(model=model, device=device, batch_size=batch_size)


def unstructured_pruning(): # sometimes increases accuracy. Finds the optimal pruning strategy
    """
    ! displays pruning graph
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    model_path = "trained_models/cifar10_wobatch.pth"
    model = load_model(device, model_path)
    model.eval()

    model, max_model, rates, accuracies = unstructured_prune_model(model, 0.2, accuracy_sacrifice=0.5, testing=run_validation, device=device, batch_size=256)
    run_validation(model, device, 256)
    run_validation(max_model, device, 256)

    plt.figure(figsize=(8, 5))
    plt.plot([r * 100 for r in rates], accuracies, marker="o", linewidth=2, label="Test Accuracy")

    plt.title("Pruning Rate vs. Model Accuracy")
    plt.xlabel("Pruning Rate (%)")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("pruning_vs_accuracy.png", dpi=150)  # saves to file
    plt.show()

def load_model(device, model_path):
    model = diff_res(deploy=True).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint)
    
    return model

def structured_prune_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data = torch.load("dataset/cifar10_train.pt", weights_only=True)
    train_images = train_data["images"].to(device)
    train_labels = train_data["labels"].to(device)

    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=device).view(1, 3, 1, 1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616], device=device).view(1, 3, 1, 1)

    train_transform = nn.Sequential(
        K.RandomCrop((32, 32), padding=4, padding_mode="reflect"),
        K.RandomHorizontalFlip(p=0.5),
        K.RandomErasing(p=0.3, scale=(0.02, 0.15)), # Slightly gentler erasing for recovery
    ).to(device)

    model_path = "trained_models/cifar10_948_diff.pth"
    model = load_model(device, model_path)
    pruner = StructuredPruner(model)

    iterative_backward_prune_and_finetune(model, pruner, fine_tune)


if __name__ == "__main__":


    pass


"""
x = torch.zeros(2,3)
x[0][0] = 5.0
x[1][0] = -2.0
importance = torch.sum(torch.abs(x), dim=(1))
print(x)
print(importance)
"""