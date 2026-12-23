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
from chdb.datastore import DataStore
from PIL import Image

class CifarDataset(Dataset):
    def __init__(self, npy_path, csv_path, transform=None):
        images = []
        with open(npy_path, 'rb') as f:
            while True:
                try:
                    images.append(np.load(f))
                except EOFError:
                    break

        self.images = np.array(images, dtype='float32') / 255.0
        self.images = np.transpose(self.images, (0, 3, 1, 2))

        self.dict = {
            "frog": 0,
            "truck": 1,
            "deer": 2,
            "automobile": 0,
            "bird": 0,
            "horse": 0,
            "ship": 0,
            "cat": 0,
            "deer": 0,
            "airplane": 0,
        }


        df = pd.read_csv(csv_path)
        self.labels = df.iloc[:, 1].values

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = torch.from_numpy(self.images[idx])
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.transform:
            image = self.transform(image)

        return image, label

class cnn_model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        pass

def test(train_path, labels, test_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    images = []
    with open(train_path, 'rb') as f:
        while True:
            try:
                images.append(np.load(f))
            except EOFError:
                break
    train_data = np.array(images)
    train_data = np.transpose(train_data, (0, 3, 1, 2))
    train_data = train_data.astype('float32') / 255.0
    # print(train_data.shape) # [50000, 3, 32, 32]

    #df = pd.read_csv(labels)
    #print(df.iloc[:, 1].values)



    
    X_tensor = torch.from_numpy(train_data)
    """
    first_img = X_tensor[5].permute(1, 2, 0).numpy()
    plt.imshow(first_img)
    plt.axis('off')  # Optional: hides axis ticks
    plt.show()
    """
    #y_tensor = torch.from_numpy(train_labels).long()

    #dataset = TensorDataset(X_tensor, y_tensor)
    #train_loader = DataLoader(dataset, batch_size=256, shuffle=True)

if __name__ == "__main__":
    train_path = "dataset/train.npy"
    test_path = "dataset/test.npy"
    labels = "dataset/trainLabels.csv"

    test(train_path, labels, test_path)