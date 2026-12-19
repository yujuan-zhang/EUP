# from Bio import SeqIO
# from protloc_mex_X.ESM2_fr import Esm2LastHiddenFeatureExtractor
# import torch
# from torch.utils.data import DataLoader
# from backend_codes.model_script import ResDNNModel, SequenceDataset, custom_collate_fn, ContinuousResidualVAE, CombinedModel
# import sys
# import pandas as pd
# import matplotlib.pyplot as plt
# import matplotlib.lines as mlines
# from matplotlib.patches import Rectangle
# from transformers import AutoTokenizer, AutoModelForMaskedLM
# import gc
# import numpy as np
#
# def process_fasta(input_file, output_file, feature_file, image_file, tokenizer, model, model_weights, params,update_progress=None):
#     df = pd.DataFrame(columns=["ID", "Sequences"])
#
#     record_list = []
#
#     # 解析FASTA文件
#     for record in SeqIO.parse(input_file, "fasta"):
#         record_list.append(pd.DataFrame({"ID": [record.id], "Sequences": [str(record.seq)]}))
#
#     # 使用 pandas.concat 合并所有的 DataFrame
#     df = pd.concat(record_list, ignore_index=True)
#
#     #删除大于4000行的氨基酸序列
#     df = df[df['Sequences'].str.len() <= 4000]
#
#     # 筛选包含'K'的序列
#     df = df[df['Sequences'].str.contains('K')]
#
#     # 定义标记K位置的函数
#     def mark_k_positions(row):
#         seq = row['Sequences']
#         k_positions = [str(i + 1) for i, char in enumerate(seq) if char == 'K']
#         return ','.join(k_positions)
#
#     # 计算Sequences的长度并添加为一个新列
#     df['Sequence_length'] = df['Sequences'].str.len()
#
#     # 应用标记K位置的函数
#     df['K_positions'] = df.apply(mark_k_positions, axis=1)
#
#     # 计算序列中K的数量
#     df['K_counts'] = df['Sequences'].str.count('K')
#
#     # 分开K位置
#     df = df.assign(K_positions=df['K_positions'].str.split(',')).explode('K_positions')
#
#     total_k = len(df)
#
#     feature_extractor = Esm2LastHiddenFeatureExtractor(tokenizer, model, compute_cls=False, compute_eos=False, compute_mean =False, compute_segments=False, device_choose='cpu')
#     df = feature_extractor.get_last_hidden_phosphorylation_position_feature(df, sequence_name='Sequences', phosphorylation_positions ='K_positions', batch_size=1)
#
#
#
#
#     # 将前四列分离为 test_info_df
#     test_info_df = df.iloc[:, :5]
#
#     # 将剩余的列分离为 test_features
#     test_features = df.iloc[:, 5:].to_numpy()
#
#     # 计算从第五列到最后一列的新列名
#     new_columns = [f'k_feature_{i}' for i in range(1, len(df.columns) - 4)]
#
#     # 保留前四列的原始列名并添加新的列名
#     df.columns = list(df.columns[:5]) + new_columns
#
#
#     # 创建数据集
#     test_dataset = SequenceDataset(test_features, test_info_df)
#     test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=custom_collate_fn)
#     total_ksites = len(test_loader.dataset)  # dataset 中样本数（即 K 位点数）
#
#     # 定义模型参数
#     # input_dim = 100  # 输入维度，通常是特征的列数
#     # layer_dims = [1344, 64]
#
#     input_dim = 2560
#     hidden_dim = 1280
#     z_dim = 100
#     vae_model = ContinuousResidualVAE(input_dim, hidden_dim, z_dim)
#
#
#     # 强制使用CPU
#     device = torch.device("cpu")
#     print("Using device:", device)
#
#     # 加载DNN模型
#     params_path = params
#     best_params = pd.read_excel(params_path)
#     best_params = dict(zip(best_params.iloc[:, 0], best_params.iloc[:, 1]))
#     num_blocks = best_params['num_blocks']
#     layer_dims = [int(best_params[f'layer_{i}_dim']) for i in range(int(num_blocks) + 1)]
#     input_dim = 100
#     vae_100_resdnnmodel = ResDNNModel(input_dim, layer_dims)
#
#
#     # 读入组合模型权重
#
#     device = torch.device("cpu")  # 或者 "cuda"，取决于您的设备
#     model_weights_path = model_weights
#     # 组合模型
#     model = CombinedModel(vae_model, vae_100_resdnnmodel)
#
#     try:
#         model.load_state_dict(torch.load(model_weights_path, map_location=device))
#         model = model.to(device)
#     except FileNotFoundError:
#         print(f"模型权重文件未找到: {model_weights_path}")
#     except RuntimeError as e:
#         print(f"模型权重加载错误: {e}")
#
#     # 使用模型进行预测
#     model.eval()
#     predictions = []
#     k_positions_all = []
#     ids_all = []
#
#     # 假设你已经定义了 predictions、k_positions_all 和 ids_all
#     all_outputs = []  # 用于保存所有的 outputs
#     done_ksites = 0
#
#
#
#     with torch.no_grad():
#         # for features, k_positions, ids in test_loader:  # 添加了k_positions
#         #     features = features.to(device)
#         #     outputs = model(features)
#         #     outputs_1 = model.latent_forward(features)
#         for batch_idx, (features, k_positions, ids) in enumerate(test_loader):  # <- 循环每个 batch
#             features = features.to(device)
#             outputs = model(features)
#             outputs_1 = model.latent_forward(features)
#             # 保存当前 batch 的 outputs
#             all_outputs.append(outputs_1.cpu().numpy())  # 转到 CPU 并转换为 numpy 数组
#             predicted = (outputs.data > 0.5).float().cpu().numpy()
#             predictions.extend(predicted.flatten().tolist())
#             k_positions_all.extend(k_positions)
#             ids_all.extend(ids)
#             virtual_done = min((batch_idx + 1) * test_loader.batch_size, total_k)
#
#             # percent = int((batch_idx + 1) / total_batches * 100)
#             # if update_progress:
#             #     update_progress(percent)
#             done_ksites += len(k_positions)
#             if update_progress:
#                 update_progress(done_ksites, total_ksites)
#
#
#             # 推理完成后，释放模型和 tokenizer 的内存
#     del tokenizer
#     del model
#     gc.collect()  # 强制垃圾回收，释放未使用的内存
#
#     # 将所有的 outputs 合并为一个 numpy 数组
#     all_outputs = np.concatenate(all_outputs, axis=0)
#
#     # 将 all_outputs 转换为 DataFrame
#     df_all_outputs = pd.DataFrame(all_outputs)
#
#     # 生成列名 VAE_1_feature, VAE_2_feature, ...
#     df_all_outputs.columns = [f'VAE_{i + 1}_feature' for i in range(df_all_outputs.shape[1])]
#
#     # 将 ids_all 和 k_positions_all 列表中的元素组合成元组
#     combined_list = list(zip(ids_all, k_positions_all))
#
#
#
#     # 展开 combined_list 到单独的行
#     expanded_data = [(id_, kp) for id_, k_positions in combined_list for kp in k_positions]
#
#     # 转换为 DataFrame
#
#     predictions_dataframe = pd.DataFrame({
#         'ID': [id_ for id_, kp in expanded_data],
#         'K_positions': [kp for id_, kp in expanded_data],
#         'Prediction': predictions
#     })
#
#     # 合并DataFrame，基于K_positions和ID
#     merged_data = test_info_df.merge(predictions_dataframe, on=['ID', 'K_positions'])
#
#
#     feature_file_df = df.merge(predictions_dataframe, on=['ID', 'K_positions'])
#
#     # 获取列名列表
#     columns = feature_file_df.columns.tolist()
#
#     # 移除'Prediction'列，并将其插入到第六列的位置
#     columns.insert(5, columns.pop(columns.index('Prediction')))
#
#     # 重新排列DataFrame的列
#     feature_file_df = feature_file_df[columns]
#
#
#
#
#     # 合并 DataFrame
#     final_data = pd.concat([merged_data, df_all_outputs], axis=1)
#
#     # 保存df并输出
#     final_data.to_excel(output_file, index=False, engine='openpyxl')
#
#     feature_file_df.to_excel(feature_file, index=False, engine='openpyxl')
#
#
#
#
#     df = pd.DataFrame(merged_data)
#
#
#     # 根据ID分组
#     grouped = df.groupby('ID')
#
#     # 获取不同ID的数量
#     n_ids = len(grouped)
#
#     # 如果 n_ids == 1，返回的 axs 是单个对象，需要将其转换为列表
#     if n_ids == 1:
#         fig, axs = plt.subplots(figsize=(12, 3))  # 只有一个图
#         axs = [axs]  # 将其放入列表中，以便后续可以迭代
#     else:
#         fig, axs = plt.subplots(n_ids, 1, figsize=(12, 3 * n_ids), constrained_layout=True)  # 创建多个子图，纵向排列
#
#     # 创建图例元素
#     ubiquitinated = mlines.Line2D([], [], color='orange', marker='o', linestyle='None', markersize=10,
#                                   label='Ubiquitination (1)')
#     non_ubiquitinated = mlines.Line2D([], [], color='green', marker='o', linestyle='None', markersize=10,
#                                       label='Non-ubiquitination (0)')
#
#     # 绘制每个ID的图
#     for (name, group), ax in zip(grouped, axs):
#         # 处理空值和类型转换
#         group = group.dropna(subset=['K_positions', 'Prediction'])
#         group['K_positions'] = group['K_positions'].astype(int)
#
#         # 添加底部的长方形木条
#         rectangle = Rectangle((0, -0.05), max(group['K_positions']) + 10, 0.1, color='lightblue', alpha=0.6)
#         ax.add_patch(rectangle)
#
#         k_positions = group['K_positions'].tolist()
#         predictions = group['Prediction'].tolist()
#
#         # 在图中标记K的位置
#         for pos, pred in zip(k_positions, predictions):
#             color = 'orange' if pred == 1 else 'green'
#             ax.scatter(pos, 0, color=color, s=150)  # 调整大小
#
#         # 设置图表样式
#         ax.set_xlim(0, max(k_positions) + 10)
#         ax.set_ylim(-0.1, 0.1)
#         ax.set_yticks([])
#         ax.set_xlabel('Position in Sequence')
#         ax.set_title(f"Protein ID: {name} - Lysine (K) Positions and Ubiquitination")
#
#         # # 为每个子图添加图例
#         # ax.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper right')
#
#         # 为每个子图添加图例并放在左上角
#         ax.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper right', bbox_to_anchor=(0, 1), fontsize=10)
#
#     # 在画布上方添加图例（全局图例，如果需要）
#     fig.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=2)
#
#     # 调整布局，避免重叠
#     fig.tight_layout(rect=[0, 0, 1, 0.95])  # 手动调整布局
#
#     # 直接保存图片到指定路径
#     plt.savefig(image_file, format='png', dpi=300)
#
#
#
#
#
#
#
#
# if __name__ == "__main__":
#     input_file = sys.argv[1]
#     output_file = sys.argv[2]
#     feature_file = sys.argv[3]
#     image_file = sys.argv[4]
#     process_fasta(input_file, output_file, feature_file, image_file)

from Bio import SeqIO
from backend_codes.ESM2_fr import Esm2LastHiddenFeatureExtractor
import torch
from torch.utils.data import DataLoader
from backend_codes.model_script import ResDNNModel, SequenceDataset, custom_collate_fn, ContinuousResidualVAE, CombinedModel
import sys
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.patches import Rectangle
from transformers import AutoTokenizer, AutoModelForMaskedLM
import gc
import numpy as np

def process_fasta(input_file, output_file, feature_file, image_file, tokenizer, model, model_weights, params,update_progress=None, device_choose='auto'):
    df = pd.DataFrame(columns=["ID", "Sequences"])

    record_list = []

    # 解析FASTA文件
    for record in SeqIO.parse(input_file, "fasta"):
        record_list.append(pd.DataFrame({"ID": [record.id], "Sequences": [str(record.seq)]}))

    # 使用 pandas.concat 合并所有的 DataFrame
    df = pd.concat(record_list, ignore_index=True)

    #删除大于4000行的氨基酸序列
    df = df[df['Sequences'].str.len() <= 4000]

    # 筛选包含'K'的序列
    df = df[df['Sequences'].str.contains('K')]

    # 定义标记K位置的函数
    def mark_k_positions(row):
        seq = row['Sequences']
        k_positions = [str(i + 1) for i, char in enumerate(seq) if char == 'K']
        return ','.join(k_positions)

    # 计算Sequences的长度并添加为一个新列
    df['Sequence_length'] = df['Sequences'].str.len()

    # 应用标记K位置的函数
    df['K_positions'] = df.apply(mark_k_positions, axis=1)

    # 计算序列中K的数量
    df['K_counts'] = df['Sequences'].str.count('K')

    # 分开K位置
    df = df.assign(K_positions=df['K_positions'].str.split(',')).explode('K_positions')


    feature_extractor = Esm2LastHiddenFeatureExtractor(tokenizer, model, compute_cls=False, compute_eos=False, compute_mean =False, compute_segments=False, device_choose=device_choose)
    # df = feature_extractor.get_last_hidden_phosphorylation_position_feature(df, sequence_name='Sequences', phosphorylation_positions ='K_positions', batch_size=1)
    df = feature_extractor.get_last_hidden_phosphorylation_position_feature(
        df,
        sequence_name='Sequences',
        phosphorylation_positions='K_positions',
        batch_size=1,
        update_progress=update_progress,  # ✅ 新增这一行，传入 update_progress 函数
    )




    # 将前四列分离为 test_info_df
    test_info_df = df.iloc[:, :5]

    # 将剩余的列分离为 test_features
    test_features = df.iloc[:, 5:].to_numpy()

    # 计算从第五列到最后一列的新列名
    new_columns = [f'k_feature_{i}' for i in range(1, len(df.columns) - 4)]

    # 保留前四列的原始列名并添加新的列名
    df.columns = list(df.columns[:5]) + new_columns


    # 创建数据集
    test_dataset = SequenceDataset(test_features, test_info_df)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=custom_collate_fn)
    total_ksites = len(test_loader.dataset)  # dataset 中样本数（即 K 位点数）

    # 定义模型参数
    # input_dim = 100  # 输入维度，通常是特征的列数
    # layer_dims = [1344, 64]

    input_dim = 2560
    hidden_dim = 1280
    z_dim = 100
    vae_model = ContinuousResidualVAE(input_dim, hidden_dim, z_dim)


    # 强制使用CPU
    device = torch.device("cpu")
    print("Using device:", device)

    # 加载DNN模型
    params_path = params
    best_params = pd.read_excel(params_path)
    best_params = dict(zip(best_params.iloc[:, 0], best_params.iloc[:, 1]))
    num_blocks = best_params['num_blocks']
    layer_dims = [int(best_params[f'layer_{i}_dim']) for i in range(int(num_blocks) + 1)]
    input_dim = 100
    vae_100_resdnnmodel = ResDNNModel(input_dim, layer_dims)


    # 读入组合模型权重

    device = torch.device("cpu")  # 或者 "cuda"，取决于您的设备
    model_weights_path = model_weights
    # 组合模型
    model = CombinedModel(vae_model, vae_100_resdnnmodel)

    try:
        model.load_state_dict(torch.load(model_weights_path, map_location=device))
        model = model.to(device)
    except FileNotFoundError:
        print(f"模型权重文件未找到: {model_weights_path}")
    except RuntimeError as e:
        print(f"模型权重加载错误: {e}")

    # 使用模型进行预测
    model.eval()
    predictions = []
    k_positions_all = []
    ids_all = []

    # 假设你已经定义了 predictions、k_positions_all 和 ids_all
    all_outputs = []  # 用于保存所有的 outputs




    with torch.no_grad():
        # for features, k_positions, ids in test_loader:  # 添加了k_positions
        #     features = features.to(device)
        #     outputs = model(features)
        #     outputs_1 = model.latent_forward(features)
        for batch_idx, (features, k_positions, ids) in enumerate(test_loader):  # <- 循环每个 batch
            features = features.to(device)
            outputs = model(features)
            outputs_1 = model.latent_forward(features)
            # 保存当前 batch 的 outputs
            all_outputs.append(outputs_1.cpu().numpy())  # 转到 CPU 并转换为 numpy 数组
            predicted = (outputs.data > 0.5).float().cpu().numpy()
            predictions.extend(predicted.flatten().tolist())
            k_positions_all.extend(k_positions)
            ids_all.extend(ids)

            # percent = int((batch_idx + 1) / total_batches * 100)
            # if update_progress:
            #     update_progress(percent)



            # 推理完成后，释放模型和 tokenizer 的内存
    del tokenizer
    del model
    gc.collect()  # 强制垃圾回收，释放未使用的内存

    # 将所有的 outputs 合并为一个 numpy 数组
    all_outputs = np.concatenate(all_outputs, axis=0)

    # 将 all_outputs 转换为 DataFrame
    df_all_outputs = pd.DataFrame(all_outputs)

    # 生成列名 VAE_1_feature, VAE_2_feature, ...
    df_all_outputs.columns = [f'VAE_{i + 1}_feature' for i in range(df_all_outputs.shape[1])]

    # 将 ids_all 和 k_positions_all 列表中的元素组合成元组
    combined_list = list(zip(ids_all, k_positions_all))



    # 展开 combined_list 到单独的行
    expanded_data = [(id_, kp) for id_, k_positions in combined_list for kp in k_positions]

    # 转换为 DataFrame

    predictions_dataframe = pd.DataFrame({
        'ID': [id_ for id_, kp in expanded_data],
        'K_positions': [kp for id_, kp in expanded_data],
        'Prediction': predictions
    })

    # 合并DataFrame，基于K_positions和ID
    merged_data = test_info_df.merge(predictions_dataframe, on=['ID', 'K_positions'])


    feature_file_df = df.merge(predictions_dataframe, on=['ID', 'K_positions'])

    # 获取列名列表
    columns = feature_file_df.columns.tolist()

    # 移除'Prediction'列，并将其插入到第六列的位置
    columns.insert(5, columns.pop(columns.index('Prediction')))

    # 重新排列DataFrame的列
    feature_file_df = feature_file_df[columns]




    # 合并 DataFrame
    final_data = pd.concat([merged_data, df_all_outputs], axis=1)

    # 保存df并输出
    final_data.to_excel(output_file, index=False, engine='openpyxl')

    feature_file_df.to_excel(feature_file, index=False, engine='openpyxl')




    df = pd.DataFrame(merged_data)


    # 根据ID分组
    grouped = df.groupby('ID')

    # 获取不同ID的数量
    n_ids = len(grouped)

    # 如果 n_ids == 1，返回的 axs 是单个对象，需要将其转换为列表
    if n_ids == 1:
        fig, axs = plt.subplots(figsize=(12, 3))  # 只有一个图
        axs = [axs]  # 将其放入列表中，以便后续可以迭代
    else:
        fig, axs = plt.subplots(n_ids, 1, figsize=(12, 3 * n_ids), constrained_layout=True)  # 创建多个子图，纵向排列

    # 创建图例元素
    ubiquitinated = mlines.Line2D([], [], color='orange', marker='o', linestyle='None', markersize=10,
                                  label='Ubiquitination (1)')
    non_ubiquitinated = mlines.Line2D([], [], color='green', marker='o', linestyle='None', markersize=10,
                                      label='Non-ubiquitination (0)')

    # 绘制每个ID的图
    for (name, group), ax in zip(grouped, axs):
        # 处理空值和类型转换
        group = group.dropna(subset=['K_positions', 'Prediction'])
        group['K_positions'] = group['K_positions'].astype(int)

        # 添加底部的长方形木条
        rectangle = Rectangle((0, -0.05), max(group['K_positions']) + 10, 0.1, color='lightblue', alpha=0.6)
        ax.add_patch(rectangle)

        k_positions = group['K_positions'].tolist()
        predictions = group['Prediction'].tolist()

        # 在图中标记K的位置
        for pos, pred in zip(k_positions, predictions):
            color = 'orange' if pred == 1 else 'green'
            ax.scatter(pos, 0, color=color, s=150)  # 调整大小

        # 设置图表样式
        ax.set_xlim(0, max(k_positions) + 10)
        ax.set_ylim(-0.1, 0.1)
        ax.set_yticks([])
        ax.set_xlabel('Position in Sequence')
        ax.set_title(f"Protein ID: {name} - Lysine (K) Positions and Ubiquitination")

        # # 为每个子图添加图例
        # ax.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper right')

        # 为每个子图添加图例并放在左上角
        ax.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper right', bbox_to_anchor=(0, 1), fontsize=10)

    # 在画布上方添加图例（全局图例，如果需要）
    fig.legend(handles=[ubiquitinated, non_ubiquitinated], loc='upper center', bbox_to_anchor=(0.5, 1.1), ncol=2)

    # 调整布局，避免重叠
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # 手动调整布局

    # 直接保存图片到指定路径
    plt.savefig(image_file, format='png', dpi=300)
    plt.close(fig)








if __name__ == "__main__":
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    feature_file = sys.argv[3]
    image_file = sys.argv[4]
    process_fasta(input_file, output_file, feature_file, image_file)
