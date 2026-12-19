from backend_codes.model_script import  SequenceDataset, custom_collate_fn
import pandas as pd
import numpy as np
import gc  # Garbage Collector
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.nn.init as init
import shap
import seaborn as sns
from scipy.stats import mannwhitneyu
import captum.attr as ca
from matplotlib.gridspec import GridSpec
from torch.utils.data import Dataset
from matplotlib.colors import LinearSegmentedColormap
import sys



### Define required components
# class ResDNNModel(nn.Module):
#     class ResBlock(nn.Module):
#         def __init__(self, in_dim, out_dim):
#             super(ResDNNModel.ResBlock, self).__init__()
#             self.fc1 = nn.Linear(in_dim, out_dim)
#             init.kaiming_normal_(self.fc1.weight, nonlinearity='leaky_relu')
#             self.bn1 = nn.BatchNorm1d(out_dim)
#
#             self.fc2 = nn.Linear(out_dim, out_dim)
#             init.kaiming_normal_(self.fc2.weight, nonlinearity='leaky_relu')
#             self.bn2 = nn.BatchNorm1d(out_dim)
#
#             self.activation_fn = get_activation_fn()
#
#             if in_dim != out_dim:
#                 self.downsample = nn.Linear(in_dim, out_dim)
#                 init.kaiming_normal_(self.downsample.weight, nonlinearity='leaky_relu')
#             else:
#                 self.downsample = None
#
#         def forward(self, x):
#             identity = x
#             out = self.activation_fn(self.bn1(self.fc1(x)))
#             out = self.activation_fn(self.bn2(self.fc2(out)))
#
#             if self.downsample is not None:
#                 identity = self.downsample(identity)
#                 out += identity
#             return out
#
#     def __init__(self, input_dim, layer_dims):
#         super(ResDNNModel, self).__init__()
#         self.fc1 = nn.Linear(input_dim, layer_dims[0])
#         init.kaiming_normal_(self.fc1.weight, nonlinearity='leaky_relu')
#         self.bn1 = nn.BatchNorm1d(layer_dims[0])
#
#         self.resblocks = nn.ModuleList()
#         for i in range(len(layer_dims) - 1):
#             self.resblocks.append(self.ResBlock(layer_dims[i], layer_dims[i + 1]))
#
#         self.fc_out = nn.Linear(layer_dims[-1], 1)
#         init.kaiming_normal_(self.fc_out.weight, nonlinearity='sigmoid')
#
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.bn1(x)
#         x = F.leaky_relu(x, inplace=False)  # Disable in-place operation
#         for block in self.resblocks:
#             x = block(x)
#         x = self.fc_out(x)
#         return x
#
#
# # Dataset definition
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
#         labels = group['Label'].values
#
#         return feature_value, labels


# Custom collate function for DataLoader
def custom_collate_fn(batch):
    features_list = []
    labels_list = []

    for features, labels in batch:
        features_tensor = torch.tensor(features, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.long)
        features_list.append(features_tensor)
        labels_list.append(labels_tensor)

    # Stack features using torch.vstack
    batch_features = torch.vstack(features_list)

    # Concatenate labels using torch.cat
    batch_labels = torch.cat(labels_list)

    return batch_features, batch_labels


# Get activation function
def get_activation_fn():
    return nn.LeakyReLU(inplace=False)  # Disable in-place operation


def get_nonlinearity():
    return 'leaky_relu'


# # Initialize IG and calculate integrated gradients
# def init_ig_analysis(model, X_train, device):
#     """Initialize the Integrated Gradients and return IG values."""
#     model.eval()  # Ensure the model is in evaluation mode
#     X_train_tensor = torch.Tensor(X_train.values).to(device)
#
#     # Dynamically adjust sample size for IG background data (maximum of 200 or total rows in X_train)
#     sample_size = min(200, X_train.shape[0])  # Use 200 or total rows if less than 200
#     np.random.seed(0)
#     background_index = np.random.choice(X_train.shape[0], size=sample_size, replace=False)
#     background_data = X_train.iloc[background_index].values
#     background_data_tensor = torch.Tensor(background_data).to(device)
#
#     # Initialize Integrated Gradients
#     ig = ca.IntegratedGradients(model)
#     baseline = background_data_tensor.mean(dim=0, keepdim=True)  # 这将返回一个形状为 (1, feature_size) 的张量
#     ig_values = ig.attribute(X_train_tensor, baselines=baseline, target=0)
#     return ig_values
#
#
# # 绘制SHAP总结图
# def plot_shap_summary_on_ax(ig_values, X_train, ax=None, cmap=None, plot_size=(10, 30)):
#     """在指定的轴上绘制SHAP总结图"""
#     if ax is None:
#         fig, ax = plt.subplots(figsize=plot_size)
#
#     # 确保 X_train 是 pandas DataFrame
#     if isinstance(X_train, torch.Tensor):
#         X_train = pd.DataFrame(X_train.numpy(), columns=[f"VAE_{i}" for i in range(X_train.shape[1])])
#
#     # 定义自定义颜色
#     custom_colors = ["#F47F72", "#43D5D5"]
#     cmap = LinearSegmentedColormap.from_list("custom_cmap", custom_colors)
#
#     # 创建一个空白的SHAP图，用于指定轴
#     shap.summary_plot(ig_values, X_train, cmap=cmap, show=False, plot_size=plot_size)
#
#     # 获取当前子图和色条的位置
#     box = ax.get_position()
#     ax.set_position([box.x0 + 0.12, box.y0, box.width, box.height])  # 将 x0 坐标右移 0.1
#
#     # 手动调整色条的位置
#     colorbar = ax.get_figure().axes[-1]  # SHAP自动生成的色条通常是最后一个轴
#     colorbar.set_position([box.x0 + 0.92, box.y0, 0.02, box.height])  # 将色条右移
#
#     plt.sca(ax)
#
#
# # 计算并绘制SHAP依赖图
# def plot_highest_contributing_feature(ig_values, X_train, ax=None):
#     """绘制SHAP依赖图，展示最重要特征的动态尺度"""
#     if ax is None:
#         fig, ax = plt.subplots(figsize=(10, 30))
#
#     # 将 ig_values 转换为 PyTorch 张量
#     ig_values_tensor = torch.from_numpy(ig_values)
#
#     # 找出贡献最大的特征的索引
#     highest_contributing_feature_idx = torch.argmax(torch.abs(ig_values_tensor).mean(dim=0)).item()
#
#     # 获取该特征的名称
#     feature_name = X_train.columns[highest_contributing_feature_idx]
#
#     # 获取该特征的值和对应的SHAP值
#     feature_values = X_train.iloc[:, highest_contributing_feature_idx].values
#     ig_values_for_feature = ig_values_tensor[:, highest_contributing_feature_idx].numpy()
#
#     # 添加抖动（jitter）减少重叠
#     jitter_strength = 0.01 * (feature_values.max() - feature_values.min())
#     feature_values_jittered = feature_values + np.random.normal(0, jitter_strength, size=feature_values.shape)
#     ig_values_jittered = ig_values_for_feature + np.random.normal(0, jitter_strength, size=ig_values_for_feature.shape)
#
#     # 设置主图和边缘直方图
#     ax_histx = ax.inset_axes([0, 1.02, 1, 0.15], sharex=ax)
#     ax_histy = ax.inset_axes([1.02, 0, 0.15, 1], sharey=ax)
#
#     # 创建热图（hexbin）密度图
#     hexbin = ax.hexbin(feature_values_jittered, ig_values_jittered, gridsize=50, cmap="Reds", mincnt=1)
#
#     # 绘制边缘直方图
#     ax_histx.hist(feature_values, bins=30, color="skyblue", edgecolor="black", alpha=0.8)
#     ax_histy.hist(ig_values_for_feature, bins=30, color="skyblue", edgecolor="black", orientation="horizontal",
#                   alpha=0.8)
#
#     # 设置标签和标题
#     ax.set_xlabel(f"Feature value of {feature_name}")
#     ax.set_ylabel("SHAP value")
#     ax.set_title(f"SHAP Dependence Plot for {feature_name}")
#
#     # 动态调整x和y的坐标范围
#     x_min, x_max = feature_values_jittered.min() - jitter_strength, feature_values_jittered.max() + jitter_strength
#     y_min, y_max = ig_values_jittered.min() - jitter_strength, ig_values_jittered.max() + jitter_strength
#
#     ax.set_xlim(x_min, x_max)
#     ax.set_ylim(y_min, y_max)
#
#     # 关闭边缘直方图的坐标轴标签
#     ax_histx.set_axis_off()
#     ax_histy.set_axis_off()
#
#     if ax is None:
#         plt.show()
#
#
# # 用于计算并绘制 Ridge Plot
# def plot_ridgeplot(X_train, ig_values, ax=None):
#     """绘制基于SHAP重要性的前四个特征的Ridge Plot"""
#     if ax is None:
#         fig, ax = plt.subplots(figsize=(10, 30))
#
#     # 将 ig_values 转换为 PyTorch 张量
#     ig_values_tensor = torch.from_numpy(ig_values)
#
#     feature_importance = torch.mean(torch.abs(ig_values_tensor), dim=0)
#     feature_names = X_train.columns
#
#     # 创建特征重要性 DataFrame
#     feature_importance_df = pd.DataFrame({
#         'Feature': feature_names,
#         'Importance': feature_importance
#     })
#
#     # 按重要性排序，选择前四个特征
#     top_4_features = feature_importance_df.sort_values(by='Importance', ascending=False).head(4)
#
#     num_features = len(top_4_features['Feature'])
#     custom_palette = ["#32AEEC", "#E3863C", "#E9262E", "#712A7D"]
#     palette = sns.color_palette(custom_palette, num_features)
#
#     # 绘制多个特征的 KDE 图
#     for i, feature in enumerate(top_4_features['Feature']):
#         sns.kdeplot(X_train[feature], label=feature, fill=True, alpha=0.25, lw=1, color=palette[i], ax=ax)
#
#     ax.set_title('Ridge Plot of Top 4 Features Based on SHAP Importance')
#     ax.set_xlabel('Feature Value')
#     ax.set_ylabel('Density')
#     ax.legend(loc='upper right')
#     box = ax.get_position()
#     ax.set_position([box.x0 + 0.03, box.y0, box.width, box.height])  # 将 x0 坐标右移 0.1
#     if ax is None:
#         plt.show()
#
#
# # 对 SHAP 值进行对数变换
# def log_transform_ig_values(ig_values):
#     """Apply log transformation to SHAP values and avoid log of zero."""
#     ig_values = np.where(ig_values == 0, 1e-6, ig_values)  # Replace zero values to avoid log(0)
#     return np.log10(np.abs(ig_values))
#
#
# # Mann-Whitney U Test
# def perform_mann_whitney_u(ig_values, main_feature_values):
#     """Perform Mann-Whitney U test between the main feature and other selected features."""
#     # 如果 ig_values 是 Tensor，则先转换为 numpy
#     if isinstance(ig_values, torch.Tensor):
#         ig_values = ig_values.numpy()
#     if isinstance(main_feature_values, torch.Tensor):
#         main_feature_values = main_feature_values.numpy()
#
#     p_values = []
#     for feature_values in ig_values.T:
#         stat, p = mannwhitneyu(main_feature_values, feature_values, alternative='two-sided')
#         p_values.append(p)
#     return p_values
#
#
# # 绘制对数变换后的 SHAP 值和 Mann-Whitney U 检验结果
# def plot_log_swarmplot_with_stats(X_train, ig_values, ax=None):
#     """Plot Swarm plot for log-transformed SHAP values and display Mann-Whitney U p-values and means."""
#     # 确保 ig_values 是 PyTorch Tensor 类型
#     if not isinstance(ig_values, torch.Tensor):
#         ig_values_tensor = torch.from_numpy(ig_values).float()  # 转换为 float 类型
#     else:
#         ig_values_tensor = ig_values  # 已经是 Tensor，直接使用
#
#     # 对 SHAP 值进行对数变换 (转换为 numpy 数组，因为 log_transform_ig_values 接受 numpy 输入)
#     log_ig_values = log_transform_ig_values(ig_values_tensor.numpy())
#
#     # 计算特征重要性
#     feature_importance = ig_values_tensor.abs().mean(dim=0)
#     feature_names = X_train.columns
#
#     # 将 feature_importance 转换为 numpy.ndarray，确保兼容性
#     feature_importance_np = feature_importance.numpy()
#
#     # 创建特征重要性 DataFrame
#     feature_importance_df = pd.DataFrame({
#         'Feature': feature_names,
#         'Importance': feature_importance_np  # 转换后的 numpy 数组
#     })
#
#     # 按重要性排序，选择前四个特征
#     top_4_features = feature_importance_df.sort_values(by='Importance', ascending=False).head(4)
#
#     # 提取用于 Mann-Whitney U 检验的前四个特征的 SHAP 值
#     main_feature_ig_values = ig_values_tensor[:, X_train.columns.get_loc(top_4_features['Feature'].iloc[0])]
#     ig_values_top4 = ig_values_tensor[:, [X_train.columns.get_loc(f) for f in top_4_features['Feature']]]
#
#     # 进行 Mann-Whitney U 检验
#     p_values = perform_mann_whitney_u(ig_values_top4[:, 1:], main_feature_ig_values)  # 比较主特征与其他三个特征
#     mean_values = ig_values_top4.mean(dim=0).numpy()  # 使用 torch.mean 计算均值，并转换为 numpy 数组
#
#     # 创建对数变换后的 SHAP 值 DataFrame
#     log_ig_values_top4 = log_ig_values[:, [X_train.columns.get_loc(f) for f in top_4_features['Feature']]]
#     df_top4 = pd.DataFrame(log_ig_values_top4, columns=top_4_features['Feature'])
#
#     # 将 DataFrame 转换为长格式，以便用 seaborn 绘图
#     df_melted = df_top4.melt(var_name='Feature', value_name='Log_SHAP_Value')
#
#     # 动态计算 y 轴的范围
#     y_min, y_max = log_ig_values_top4.min().min(), log_ig_values_top4.max().max()
#     y_range = y_max - y_min
#
#     # 如果没有提供 ax，则创建一个新的图形
#     if ax is None:
#         fig, ax = plt.subplots(figsize=(10, 6))
#
#     # 绘制每个特征的 swarmplot
#     custom_palette = ["#32AEEC", "#E3863C", "#E9262E", "#712A7D"]
#     sns.swarmplot(x='Feature', y='Log_SHAP_Value', data=df_melted, palette=custom_palette, size=2, ax=ax)
#
#     # 在 swarmplot 上方动态放置均值
#     for i, mean_value in enumerate(mean_values):
#         ax.text(i, y_max + 0.5, f'Mean: {mean_value:.6f}', ha='center', fontsize=10)
#
#     # 动态放置 p 值和连接线
#     positions = [0.5, 1.5, 2.5]
#     y_positions = [y_max + 1.5, y_max + 1.25, y_max + 1]
#     for idx, (p_value, pos, y_pos) in enumerate(zip(p_values, positions, y_positions)):
#         # 显示 p 值
#         ax.text(pos + 0.5, y_pos, f'P = {p_value:.2e}', ha='center', fontsize=10)
#         # 连接 p 值的线条
#         ax.plot([-0.5, pos + 0.25], [y_pos + 0.075, y_pos + 0.075], color='black', linewidth=1)
#
#     # 设置动态 y 轴范围，并添加缓冲
#     ax.set_xlim(-0.5, 3.5)
#     ax.set_ylim(y_min - 0.1, y_max + 2)
#
#     ax.set_title('Swarm Plot of Log-Transformed SHAP Values with Mann-Whitney U Test (Top 4 Features)')
#     ax.set_xlabel('Feature')
#     ax.set_ylabel('Log SHAP Value')
#     ax.tick_params(axis='x', labelsize=10)
#     box = ax.get_position()
#     ax.set_position([box.x0 + 0.03, box.y0, box.width, box.height])  # 将 x0 坐标右移 0.1
#     # 仅在未提供外部 ax 时显示图形
#     if ax is None:
#         plt.show()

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

    def __init__(self, input_dim, hidden_dim=1280, z_dim=100, loss_type='RMSE', reduction='mean'):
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


best_params = {
    'num_blocks': 1,
    'layer_0_dim': 1344,
    'layer_1_dim': 64,
}
num_blocks = best_params['num_blocks']
layer_dims = [int(best_params[f'layer_{i}_dim']) for i in range(int(num_blocks) + 1)]


class CVAE(ContinuousResidualVAE):
    def __init__(self, input_dim, hidden_dim=1280, z_dim=100, num_classes=1, loss_type='RMSE', reduction='mean'):
        super().__init__(input_dim, hidden_dim, z_dim, loss_type, reduction)

        # 使用 DNNLinearModel 作为分类头
        self.classifier = ResDNNModel(z_dim, layer_dims)

        # 使用 BCE Loss 作为分类损失
        self.classification_loss = nn.BCEWithLogitsLoss()

    def forward(self, x):
        """
        前向传播，返回重建结果、分类结果、潜在变量和日志方差
        """
        mu, logvar = self.encode(x.view(-1, x.shape[1]))
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        class_logits = self.classifier(z)  # 分类头输出 logits
        return class_logits  ##recon_x, class_logits, mu, logvar, z

    def loss_function(self, recon_x, x, class_logits, labels, mu, logvar, beta=1.0, gamma=1.0):
        """
        损失函数：包括重建损失、KL损失和分类损失
        :param recon_x: 重建输出
        :param x: 输入数据
        :param class_logits: 分类头的输出
        :param labels: 分类任务的真实标签
        :param mu: 均值
        :param logvar: 日志方差
        :param beta: KL散度的权重
        :param gamma: 分类损失的权重
        """
        # VAE 重建损失和 KL 损失
        vae_loss = super().loss_function(recon_x, x, mu, logvar, beta=beta)

        # 分类损失
        labels = labels.view_as(class_logits)
        classification_loss = self.classification_loss(class_logits, labels)

        # 总损失
        total_loss = vae_loss + gamma * classification_loss
        return total_loss, vae_loss, classification_loss


# Initialize IG and calculate integrated gradients
def init_ig_analysis(model, X_train, device):
    """Initialize the Integrated Gradients and return IG values."""
    model.eval()  # Ensure the model is in evaluation mode
    X_train_tensor = torch.Tensor(X_train.values).to(device)

    # Dynamically adjust sample size for IG background data (maximum of 200 or total rows in X_train)
    sample_size = min(200, X_train.shape[0])  # Use 200 or total rows if less than 200
    np.random.seed(0)
    background_index = np.random.choice(X_train.shape[0], size=sample_size, replace=False)
    background_data = X_train.iloc[background_index].values
    background_data_tensor = torch.Tensor(background_data).to(device)

    # Initialize Integrated Gradients
    ig = ca.IntegratedGradients(model)
    # ig_values = ig.attribute(X_train_tensor, baselines=background_data_tensor, target=0)
    # 但是它的形状可能不正确，这里我们取其均值作为基线
    baseline = background_data_tensor.mean(dim=0, keepdim=True)  # 这将返回一个形状为 (1, feature_size) 的张量

    # 然后使用这个基线调用 ig.attribute
    ig_values = ig.attribute(X_train_tensor, baselines=baseline, target=0)
    return ig_values


def plot_IG_summary_on_ax(ig_values, X_train, ax=None, cmap=None, plot_size=(30, 30)):
    """在指定的轴上绘制SHAP总结图"""
    if ax is None:
        fig, ax = plt.subplots(figsize=plot_size)  # 如果没有传入ax，就创建一个新的子图

    # 确保 X_train 是 pandas DataFrame
    if isinstance(X_train, torch.Tensor):
        X_train = pd.DataFrame(X_train.numpy(), columns=[f"K_feature_{i}" for i in range(X_train.shape[1])])

    # 定义自定义颜色
    custom_colors = ["#43D5D5", "#F47F72"]
    cmap = LinearSegmentedColormap.from_list("custom_cmap", custom_colors)

    # 更新字体设置
    plt.rcParams.update({
        #'font.family': 'Times New Roman',  # 你可以选择任何你系统中安装的字体
        'font.size': 20,  # 全局字体大小
    })

    # 绘制SHAP总结图
    shap.summary_plot(ig_values, X_train, cmap=cmap, show=False, plot_size=plot_size, max_display=30)

    # 手动调整色条的位置
    colorbar = ax.get_figure().axes[-1]  # SHAP自动生成的色条通常是最后一个轴

    # 设置色条的刻度标签字体大小
    if colorbar:
        colorbar.tick_params(labelsize=20)

        # 如果色条有垂直标签，设置其字体大小
        if colorbar.get_ylabel():
            colorbar.set_ylabel(colorbar.get_ylabel(), size=20, fontweight='bold')

    # 设置标题
    ax.set_title("IG Summary Plot", pad=20, fontsize=20, fontweight='bold')

    # 显式设置X轴标签的字体大小
    ax.set_xlabel("IG value (impact on cVAE_ResDNNModel output)", fontsize=20, fontweight='bold')

    # 设置X轴和Y轴刻度标签的字体大小
    ax.tick_params(axis='x', labelsize=20, labelcolor='black', width=2, length=8, direction='inout', which='both')
    ax.tick_params(axis='y', labelsize=20, labelcolor='black', width=2, length=8, direction='inout', which='both')

    # 显示绘制的图形
    plt.sca(ax)


# 绘制特征依赖图的函数
def plot_top_features_dependency(ig_values, X_train, top_n=4, ax=None):
    """
    计算特征的重要性并绘制贡献度最高的前top_n个特征的依赖图。

    参数:
        ig_values (numpy.ndarray): IG值数组。
        X_train (pandas.DataFrame): 训练数据。
        top_n (int): 要绘制的最重要特征的数量，默认为4。
        ax (matplotlib.axes._subplots.AxesSubplot or None): 绘制图形的Axes对象。
    """
    # 如果没有提供ax，则创建一个新的figure和axes
    if ax is None:
        fig, ax = plt.subplots(1, top_n, figsize=(5 * top_n, 5))
    else:
        fig = ax[0].figure  # 获取第一个ax的figure

    # 计算每个特征的重要性
    feature_importance = np.mean(np.abs(ig_values), axis=0)
    # 获取最重要的特征索引
    top_indices = np.argsort(feature_importance)[::-1][:top_n]

    # 定义用于不同子图的颜色列表
    colors = ["#32AEEC", "#E3863C", "#E9262E", "#712A7D"]  # 你可以根据需要修改这个颜色列表

    for i, idx in enumerate(top_indices):
        ax_i = ax[i]  # 从ax数组中获取当前的Axes对象
        feature_name = X_train.columns[idx]
        feature_values = X_train.iloc[:, idx].values
        ig_values_for_feature = ig_values[:, idx]

        # 使用对应的color绘制散点图
        sns.scatterplot(
            x=feature_values,
            y=ig_values_for_feature,
            color=colors[i],
            ax=ax_i
        )

        ax_i.set_xlabel(f"Feature value of {feature_name}", fontsize=20, fontweight='bold')
        ax_i.set_ylabel("IG value", fontsize=20, fontweight='bold')
        ax_i.set_title(f"Dependence Plot for {feature_name}", fontsize=20, fontweight='bold')

        # 创建顶部的小直方图
        ax_histx = ax_i.inset_axes([0, 1.02, 1, 0.15], sharex=ax_i)
        ax_histx.hist(feature_values, bins=30, color=colors[i], edgecolor="black", alpha=0.8)
        ax_histx.set_axis_off()

        # 创建右侧的小直方图
        ax_histy = ax_i.inset_axes([1.02, 0, 0.15, 1], sharey=ax_i)
        ax_histy.hist(ig_values_for_feature, bins=30, color=colors[i], edgecolor="black", orientation="horizontal",
                      alpha=0.8)
        ax_histy.set_axis_off()

        # 调整子图之间的间距
        # plt.tight_layout()


# 用于计算并绘制 Ridge Plot
def plot_ridgeplot(X_train, ig_values, ax=None):
    """绘制基于SHAP重要性的前四个特征的Ridge Plot"""

    # 将 ig_values 转换为 PyTorch 张量
    ig_values_tensor = torch.from_numpy(ig_values)

    feature_importance = torch.mean(torch.abs(ig_values_tensor), dim=0)
    feature_names = X_train.columns

    # 创建特征重要性 DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance
    })

    # 按重要性排序，选择前四个特征
    top_4_features = feature_importance_df.sort_values(by='Importance', ascending=False).head(4)

    num_features = len(top_4_features['Feature'])
    custom_palette = ["#32AEEC", "#E3863C", "#E9262E", "#712A7D"]
    palette = sns.color_palette(custom_palette, num_features)

    # 绘制多个特征的 KDE 图
    for i, feature in enumerate(top_4_features['Feature']):
        sns.kdeplot(X_train[feature], label=feature, fill=True, alpha=0.15, lw=1, color=palette[i], ax=ax)

    ax.set_title('Ridge Plot of Top 4 Features Based on IG Importance')
    ax.set_xlabel('Feature Value', fontsize=20, fontweight='bold')
    ax.set_ylabel('Density', fontsize=20, fontweight='bold')
    ax.legend(loc='upper right')
    box = ax.get_position()
    ax.set_position([box.x0 + 0.03, box.y0, box.width, box.height])  # 将 x0 坐标右移 0.1
    if ax is None:
        plt.show()


# 对 IG 值进行对数变换
def log_transform_ig_values(ig_values):
    """Apply log transformation to SHAP values and avoid log of zero."""
    ig_values = np.where(ig_values == 0, 1e-6, ig_values)  # Replace zero values to avoid log(0)
    return np.log10(np.abs(ig_values))


# Mann-Whitney U Test
def perform_mann_whitney_u(ig_values, main_feature_values):
    p_values = []
    for feature_values in ig_values.T:  # 对每个特征计算
        stat, p = mannwhitneyu(main_feature_values, feature_values, alternative='two-sided')
        p_values.append(p)
    return p_values


# 绘制对数变换后的 SHAP 值和 Mann-Whitney U 检验结果
def plot_log_swarmplot_with_stats(X_train, ig_values, ax=None, point_size=1):
    """Plot Swarm plot for log-transformed SHAP values and display Mann-Whitney U p-values and medians."""
    # 确保 ig_values 是 PyTorch Tensor 类型
    if not isinstance(ig_values, torch.Tensor):
        ig_values_tensor = torch.from_numpy(ig_values).float()  # 转换为 float 类型
    else:
        ig_values_tensor = ig_values  # 已经是 Tensor，直接使用

    # 对 IG 值进行对数变换 (转换为 numpy 数组，因为 log_transform_ig_values 接受 numpy 输入)
    log_ig_values = log_transform_ig_values(ig_values_tensor.numpy())

    # 计算特征重要性
    feature_importance = ig_values_tensor.abs().mean(dim=0)
    feature_names = X_train.columns

    # 将 feature_importance 转换为 numpy 数组
    feature_importance_np = feature_importance.numpy()

    # 创建特征重要性 DataFrame
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': feature_importance_np  # 转换后的 numpy 数组
    })

    # 按重要性排序，选择前四个特征
    top_4_features = feature_importance_df.sort_values(by='Importance', ascending=False).head(4)
    # 确保 ig_values 是 PyTorch Tensor 类型
    if not isinstance(log_ig_values, torch.Tensor):
        log_ig_values_tensor = torch.from_numpy(log_ig_values).float()  # 转换为 float 类型
    else:
        log_ig_values_tensor = log_ig_values  # 已经是 Tensor，直接使用
    # 提取用于 Mann-Whitney U 检验的前四个特征的 IG 值
    main_feature_ig_values = ig_values_tensor[:, X_train.columns.get_loc(top_4_features['Feature'].iloc[0])]
    ig_values_top4 = ig_values_tensor[:, [X_train.columns.get_loc(f) for f in top_4_features['Feature']]]
    log_ig_values_top4 = log_ig_values_tensor[:, [X_train.columns.get_loc(f) for f in top_4_features['Feature']]]
    # 进行 Mann-Whitney U 检验
    p_values = perform_mann_whitney_u(ig_values_top4[:, 1:], main_feature_ig_values)  # 比较主特征与其他三个特征
    median_values = np.median(log_ig_values_top4, axis=0)  # 使用 numpy.median 计算中位数

    # 创建对数变换后的 IG 值 DataFrame
    log_ig_values_top4 = log_ig_values[:, [X_train.columns.get_loc(f) for f in top_4_features['Feature']]]
    df_top4 = pd.DataFrame(log_ig_values_top4, columns=top_4_features['Feature'])

    # 将 DataFrame 转换为长格式，以便用 seaborn 绘图
    df_melted = df_top4.melt(var_name='Feature', value_name='Log_IG_Value')

    # 动态计算 y 轴的范围
    y_min, y_max = log_ig_values_top4.min().min(), log_ig_values_top4.max().max()
    y_range = y_max - y_min
    # 绘制每个特征的 swarmplot
    custom_palette = ["#32AEEC", "#E3863C", "#E9262E", "#712A7D"]
    sns.swarmplot(x='Feature', y='Log_IG_Value', data=df_melted, palette=custom_palette, size=point_size, ax=ax)

    # 在 swarmplot 上方动态放置中位数
    for i, median_value in enumerate(median_values):
        ax.text(i, y_max + 0.5, f'Median: {median_value:.3f}', ha='center')  # , fontsize=20)

    # 动态放置 p 值和连接线
    positions = [0.5, 1.5, 2.5]
    y_positions = [y_max + 1.5, y_max + 1.25, y_max + 1]
    for idx, (p_value, pos, y_pos) in enumerate(zip(p_values, positions, y_positions)):
        # 显示 p 值
        ax.text(pos + 0.5, y_pos, f'P = {p_value:.2e}', ha='center')  # , fontsize=20)
        # 连接 p 值的线条
        ax.plot([-0.5, pos + 0.1], [y_pos + 0.075, y_pos + 0.075], color='black', linewidth=1)

    # 设置动态 y 轴范围，并添加缓冲
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(y_min - 0.1, y_max + 2)

    ax.set_title('Swarm Plot of Log-Transformed IG Values with Mann-Whitney U Test (Top 4 Features)')
    ax.set_xlabel('Feature', fontsize=20, fontweight='bold')
    ax.set_ylabel('Log IG Value', fontsize=20, fontweight='bold')
    ax.tick_params(axis='x')  # , labelsize=20)
    box = ax.get_position()
    ax.set_position([box.x0 + 0.03, box.y0, box.width, box.height])  # 将 x0 坐标右移 0.1
    # # 设置X轴和Y轴刻度标签的字体大小
    # ax.tick_params(axis='x', labelsize=20)  # X轴刻度标签字体大小
    # ax.tick_params(axis='y', labelsize=20)  # Y轴刻度标签字体大小


def process_fasta(input_file,  model_weights, output_file):
    df = pd.read_excel(input_file)
    test_features = df.iloc[:, 6:].values
    test_features = np.array(test_features)



    # Create a DataFrame for test features (this helps with SHAP and feature naming)
    X_train = pd.DataFrame(test_features, columns=[f"K_feature_{i}" for i in range(test_features.shape[1])])



    # # Load model
    # input_dim = test_features.shape[1]
    # layer_dims = [1344, 64]
    # model = ResDNNModel(input_dim, layer_dims)
    # model.load_state_dict(torch.load(model_weights, map_location='cpu'))
    # model.eval()
    # # Set device
    # device = torch.device("cpu")
    # model.to(device)

    input_dim = 2560
    hidden_dim = 1280
    z_dim = 100
    model = CVAE(input_dim, hidden_dim, z_dim)
    model.load_state_dict(torch.load(model_weights, map_location='cpu'))
    model.eval()
    # Set device
    device = torch.device("cpu")
    model.to(device)

    batch_size = 128  # 根据实际情况调整批次大小
    ig_values_list = []
    print("开始计算IG_value...")
    for i in range(0, len(X_train), batch_size):
        batch_data = X_train.iloc[i:i + batch_size]
        batch_ig_values = init_ig_analysis(model, batch_data, device)
        ig_values_list.append(batch_ig_values.cpu().numpy())  # 将结果移动到CPU并转换为NumPy数组

    # 合并所有批次的结果
    ig_values = np.concatenate(ig_values_list, axis=0)
    print("IG计算完成！")



    # # 初始化SHAP值
    # ig_values = init_ig_analysis(model, X_train, device)
    #
    # # 确保 X_train 是 pandas DataFrame
    # if isinstance(X_train, torch.Tensor):
    #     X_train = pd.DataFrame(X_train.numpy(), columns=[f"VAE_{i}" for i in range(X_train.shape[1])])
    #
    # # 确保 ig_values 是 numpy（SHAP兼容）
    # if isinstance(ig_values, torch.Tensor):
    #     ig_values = ig_values.numpy()
    #
    # # 创建一个新的图形并使用 GridSpec 布局
    # fig = plt.figure(figsize=(10, 60))  # 调整高度以适应所有子图
    # gs = GridSpec(4, 1, figure=fig, hspace=0.5, height_ratios=[2, 2, 2, 2], left=0, right=1)  # 4行1列，子图间距
    #
    # ax1 = fig.add_subplot(gs[0, 0])
    # plot_shap_summary_on_ax(ig_values, X_train, ax=ax1, cmap=plt.get_cmap("coolwarm"))
    #
    # ax2 = fig.add_subplot(gs[1, 0])
    # plot_highest_contributing_feature(ig_values, X_train, ax=ax2)
    #
    # ax3 = fig.add_subplot(gs[2, 0])
    # plot_ridgeplot(X_train, ig_values, ax=ax3)
    #
    # ax4 = fig.add_subplot(gs[3, 0])
    # plot_log_swarmplot_with_stats(X_train, ig_values, ax=ax4)
    #
    # # 调整布局以适应子图
    # plt.tight_layout()
    # 创建一个新的图形并使用 GridSpec 布局
    print("开始进行绘图==============")
    # 创建一个新的图形对象，设置全局大小
    fig = plt.figure(figsize=(25, 15))
    # 设置全局字体大小
    # 设置全局字体属性
    # 更新字体设置
    plt.rcParams.update({
        #'font.family': 'Times New Roman',  # 你可以选择任何你系统中安装的字体
        'font.size': 20,  # 全局字体大小
        'font.weight': 'bold',  # 设置全局字体加粗
    })

    # 创建一个 3x4 的网格布局
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.5, 0.7, 1])  # 调整高度比例

    # 第一行第一个子图占据从第一列的一半到第四列的一半
    ax1 = fig.add_axes([0.2, 0.65, 0.7, 0.4])  # [x, y, width, height] 的比例值
    plot_IG_summary_on_ax(ig_values, X_train, ax=ax1)
    ax1.set_title("SHAP Summary", fontsize=20, fontweight='bold', pad=25)

    # 第二行的子图
    # 第二个子图 - Top Contributing Features (包含四个小子图)
    ax2_gs = gs[1, :].subgridspec(1, 4)  # 在第二行创建一个1x4的子网格
    ax2 = [fig.add_subplot(ax2_gs[i]) for i in range(4)]  # 为每个子图创建一个Axes对象
    plot_top_features_dependency(ig_values, X_train, top_n=4, ax=ax2)

    # 第三行的子图
    # 第一个子图跨越前两个网格
    ax6 = fig.add_subplot(gs[2, 0:2])  # 第三行第一列和第二列的子图
    plot_ridgeplot(X_train, ig_values, ax=ax6)
    ax6.set_title("Ridge Plot of Top 4 Features Based on IG Importance", fontsize=20, fontweight='bold', pad=25)

    # 第二个子图跨越后两个网格
    ax7 = fig.add_subplot(gs[2, 2:])  # 第三行第三列和第四列的子图
    plot_log_swarmplot_with_stats(X_train, ig_values, ax=ax7, point_size=3)
    ax7.set_title('Swarm Plot of Log-Transformed IG Values with Mann-Whitney U Test (Top 4 Features)', fontsize=20,
                  fontweight='bold', pad=25)

    # 调整整体布局
    # plt.tight_layout()
    plt.subplots_adjust(hspace=0.4, wspace=0.6)


    # 保存图形，设置300 ppi
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print("绘图完成！")


    plt.close(fig)  # 关闭图像以释放内存


if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    process_fasta(input_file, output_file)


