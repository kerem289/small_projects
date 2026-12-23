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



def test(train_path, labels, test_path):
    
    df = DataStore.from_file("data/readings.npy", format="Npy")
    print(df)



if __name__ == "__main__":
    train_path = "dataset/train.npy"
    test_path = "dataset/test.npy"
    labels = "dataset/tranLabels.csv"

    test(train_path, labels, test_path)