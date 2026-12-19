# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.data import Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split, Subset
import torch.nn.init as init

# # 定义DNN模型
# class DNNModel(nn.Module):
#     def __init__(self):
#         super(DNNModel, self).__init__()
#         self.fc1 = nn.Linear(2560, 1024)
#         self.fc2 = nn.Linear(1024, 512)
#         self.fc3 = nn.Linear(512, 128)
#         self.fc4 = nn.Linear(128, 1)
#
#     def forward(self, x):
#         x = F.relu(self.fc1(x))
#         x = F.dropout(x, 0.3)
#         x = F.relu(self.fc2(x))
#         x = F.dropout(x, 0.3)
#         x = F.relu(self.fc3(x))
#         x = torch.sigmoid(self.fc4(x))
#         return x
#
# class SequenceDataset(Dataset):
#     def __init__(self, features, info_df):
#         self.features = features
#         self.info_df = info_df
#         self.groups = self.info_df.groupby('ID')
#
#     def __len__(self):
#         return len(self.groups)
#
#     def __getitem__(self, idx):
#         group_key = list(self.groups.groups.keys())[idx]
#         group = self.groups.get_group(group_key)
#         feature_value = self.features[group.index]
#         k_positions = group['K_positions'].values  # 获取K_positions
#
#         return feature_value, k_positions, group_key
#
# def custom_collate_fn(batch):
#     features_list = []
#     k_positions_list = []  # 用于保存K_positions
#     ids_list = []  # 保存ID
#
#     for features, k_positions, group_key in batch:
#         features_tensor = torch.tensor(features, dtype=torch.float32)
#         features_list.append(features_tensor)
#         k_positions_list.append(k_positions)  # 添加K_positions
#         ids_list.append(group_key)  # 添加ID
#
#     batch_features = torch.vstack(features_list)
#     # 注意：K_positions的处理方式取决于它们的数据类型和用途
#     return batch_features, k_positions_list, ids_list


# 定义DNN模型
### 导入库

import torch.nn.init as init
import torch
from torch import nn
from torch.nn import functional as F


class ContinuousResidualVAE(nn.Module):
    class ResBlock(nn.Module):
        def __init__(self, in_dim, out_dim):
            super().__init__()
            self.fc = nn.Linear(in_dim, out_dim)
            self.bn = nn.BatchNorm1d(out_dim)
            self.dropout = nn.Dropout(0.3)
            if in_dim != out_dim:
                self.downsample = nn.Linear(in_dim, out_dim)
            else:
                self.downsample = None

        def forward(self, x):
            out = F.leaky_relu(self.bn(self.fc(x)))
            out = self.dropout(out)
            if self.downsample is not None:
                x = self.downsample(x)
            return out + x

    def __init__(self, input_dim, hidden_dim=1280, z_dim=100, loss_type='RMSE', reduction='sum'):
        super().__init__()
        # Encoder
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.dropout1 = nn.Dropout(0.3)
        self.resblock1 = self.ResBlock(hidden_dim, hidden_dim // 2)
        self.resblock2 = self.ResBlock(hidden_dim // 2, hidden_dim // 4)
        # Latent space
        self.fc21 = nn.Linear(hidden_dim // 4, z_dim)  # mu layer
        self.fc22 = nn.Linear(hidden_dim // 4, z_dim)  # logvariance layer
        # Decoder
        self.fc3 = nn.Linear(z_dim, hidden_dim // 4)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 4)
        self.dropout3 = nn.Dropout(0.3)
        self.resblock3 = self.ResBlock(hidden_dim // 4, hidden_dim // 2)
        self.resblock4 = self.ResBlock(hidden_dim // 2, hidden_dim)
        self.fc4 = nn.Linear(hidden_dim, input_dim)

        # Add attributes for loss type and reduction type
        self.loss_type = loss_type
        self.reduction = reduction

        if reduction not in ['mean', 'sum']:
            raise ValueError("Invalid reduction type. Expected 'mean' or 'sum', but got %s" % reduction)

    def encode(self, x):
        h = F.leaky_relu(self.bn1(self.fc1(x)))
        h = self.dropout1(h)
        h = self.resblock1(h)
        h = self.resblock2(h)
        return self.fc21(h), self.fc22(h)  # mu, logvariance

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)  ##取形状与std相同，且平均值为0，标准差为1的正态分布中进行采样
        return mu + eps * std

    def decode(self, z):
        h = F.leaky_relu(self.bn3(self.fc3(z)))
        h = self.dropout3(h)
        h = self.resblock3(h)
        h = self.resblock4(h)
        return self.fc4(h)  # No sigmoid here

    def forward(self, x):
        mu, logvar = self.encode(x.view(-1, x.shape[1]))
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def loss_function(self, recon_x, x, mu, logvar, beta=1.0):

        if self.loss_type == 'MSE':
            self.REC = F.mse_loss(recon_x, x.view(-1, x.shape[1]), reduction=self.reduction)
        elif self.loss_type == 'RMSE':
            self.REC = torch.sqrt(F.mse_loss(recon_x, x.view(-1, x.shape[1]), reduction=self.reduction))
        else:
            raise ValueError(f'Invalid loss type: {self.loss_type}')

        if self.reduction == 'mean':
            self.KLD = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
        else:
            self.KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        return beta * self.REC + self.KLD

    def print_neurons(self):
        print("Encoder neurons:")
        print(f"Input: {self.fc1.in_features}, Output: {self.fc1.out_features}")
        print(f"ResBlock1 - Input: {self.resblock1.fc.in_features}, Output: {self.resblock1.fc.out_features}")
        print(f"ResBlock2 - Input: {self.resblock2.fc.in_features}, Output: {self.resblock2.fc.out_features}")

        print("Latent neurons:")
        print(f"mu - Input: {self.fc21.in_features}, Output: {self.fc21.out_features}")
        print(f"logvar - Input: {self.fc22.in_features}, Output: {self.fc22.out_features}")

        print("Decoder neurons:")
        print(f"Input: {self.fc3.in_features}, Output: {self.fc3.out_features}")
        print(f"ResBlock3 - Input: {self.resblock3.fc.in_features}, Output: {self.resblock3.fc.out_features}")
        print(f"ResBlock4 - Input: {self.resblock4.fc.in_features}, Output: {self.resblock4.fc.out_features}")
        print(f"Output: {self.fc4.in_features}, Output: {self.fc4.out_features}")

    def get_model_inference_z(self, x, seed=None):
        """
        This function takes input x and returns the corresponding latent vectors z.
        If a seed is provided, it is used to make the random number generator deterministic.
        """
        self.eval()  # switch to evaluation mode
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():  # disable gradient computation
            mu, logvar = self.encode(x.view(-1, x.shape[1]))
            z = self.reparameterize(mu, logvar)
        return z


class ResDNNModel(nn.Module):
    class ResBlock(nn.Module):
        def __init__(self, in_dim, out_dim):
            super(ResDNNModel.ResBlock, self).__init__()
            self.fc1 = nn.Linear(in_dim, out_dim)
            init.kaiming_normal_(self.fc1.weight, nonlinearity='leaky_relu')
            self.bn1 = nn.BatchNorm1d(out_dim)

            self.fc2 = nn.Linear(out_dim, out_dim)
            init.kaiming_normal_(self.fc2.weight, nonlinearity='leaky_relu')
            self.bn2 = nn.BatchNorm1d(out_dim)

            self.activation_fn = get_activation_fn()

            if in_dim != out_dim:
                self.downsample = nn.Linear(in_dim, out_dim)
                init.kaiming_normal_(self.downsample.weight, nonlinearity='leaky_relu')
            else:
                self.downsample = None

        def forward(self, x):
            identity = x
            out = self.activation_fn(self.bn1(self.fc1(x)))
            out = self.activation_fn(self.bn2(self.fc2(out)))

            if self.downsample is not None:
                identity = self.downsample(identity)

            out += identity
            return out

    def __init__(self, input_dim, layer_dims):
        super(ResDNNModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, layer_dims[0])
        init.kaiming_normal_(self.fc1.weight, nonlinearity='leaky_relu')
        self.bn1 = nn.BatchNorm1d(layer_dims[0])

        self.resblocks = nn.ModuleList()
        for i in range(len(layer_dims) - 1):
            self.resblocks.append(self.ResBlock(layer_dims[i], layer_dims[i + 1]))

        self.fc_out = nn.Linear(layer_dims[-1], 1)
        init.kaiming_normal_(self.fc_out.weight, nonlinearity='sigmoid')

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = F.leaky_relu(x, inplace=False)  # 禁用原地操作
        for block in self.resblocks:
            x = block(x)
        x = self.fc_out(x)
        return x


# 创建组合模型
# 创建组合模型
class CombinedModel(nn.Module):
    def __init__(self, vae, dnn):
        super(CombinedModel, self).__init__()
        self.vae = vae
        self.dnn = dnn

    def forward(self, x):
        mu, logvar = self.vae.encode(x)  # 只使用VAE的编码器
        latent = self.vae.reparameterize(mu, logvar)
        return self.dnn(latent)

    def latent_forward(self, x):
        mu, logvar = self.vae.encode(x)  # 只使用VAE的编码器
        latent = self.vae.reparameterize(mu, logvar)
        return latent


class SequenceDataset(Dataset):
    def __init__(self, features, info_df):
        self.features = features
        self.info_df = info_df
        self.groups = self.info_df.groupby('ID')

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, idx):
        group_key = list(self.groups.groups.keys())[idx]
        group = self.groups.get_group(group_key)
        feature_value = self.features[group.index]
        k_positions = group['K_positions'].values  # 获取K_positions

        return feature_value, k_positions, group_key

def custom_collate_fn(batch):
    features_list = []
    k_positions_list = []  # 用于保存K_positions
    ids_list = []  # 保存ID

    for features, k_positions, group_key in batch:
        features_tensor = torch.tensor(features, dtype=torch.float32)
        features_list.append(features_tensor)
        k_positions_list.append(k_positions)  # 添加K_positions
        ids_list.append(group_key)  # 添加ID

    batch_features = torch.vstack(features_list)
    # 注意：K_positions的处理方式取决于它们的数据类型和用途
    return batch_features, k_positions_list, ids_list

def get_activation_fn():
    return nn.LeakyReLU(inplace=False)  # 禁用原地操作
    # return nn.LeakyReLU()


def get_nonlinearity():
    return 'leaky_relu'


import os
import torch
import numpy as np
import pandas as pd
import shap
import seaborn as sns
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
import torch.nn as nn
from scipy.stats import mannwhitneyu
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap



