# import pandas as pd
# from packaging import version
# import warnings
# import numpy as np
# from itertools import islice
# import torch
# import torch.nn as nn  # 用于定义特征投影层
# from tqdm import tqdm
# import re
#
# # ========== 版本检查 ==========
# try:
#     if version.parse(torch.__version__) < version.parse('1.12.1'):
#         warnings.warn("Your torch version is older than 1.12.1 and may not operate correctly.")
# except ImportError:
#     warnings.warn("Torch not found. Some functions will not be available.")
#
# try:
#     if version.parse(re.__version__) < version.parse('2.2.1'):
#         warnings.warn("Your re version is older than 2.2.1 and may not operate correctly.")
# except ImportError:
#     warnings.warn("re is not installed. Some features may not work as expected.")
#
# try:
#     import sklearn
#
#     if version.parse(sklearn.__version__) < version.parse('1.0.2'):
#         warnings.warn("Your sklearn version is older than 1.0.2 and may not operate correctly.")
#     from sklearn.metrics.pairwise import cosine_similarity
# except ImportError:
#     warnings.warn("Sklearn not found. Some functions will not be available.")
#
#
# # ========== 单蛋白特征提取函数 ==========
# def get_last_hidden_features_single(X_input, tokenizer, model, sequence_name='sequence', device_choose='auto'):
#     X_input = X_input.reset_index(drop=True)
#     X_outcome = pd.DataFrame()
#
#     if device_choose == 'auto':
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     elif device_choose == 'cuda':
#         if torch.cuda.is_available():
#             device = torch.device("cuda")
#         else:
#             raise TypeError("CUDA is not available. Please check your GPU settings.")
#     elif device_choose == 'cpu':
#         device = torch.device("cpu")
#
#     model.to(device)
#     # 自动获取模型隐藏层维度（650M模型为1280），投影到2560
#     hidden_dim = model.config.hidden_size
#     target_dim = 2560
#     projection = nn.Linear(in_features=hidden_dim, out_features=target_dim).to(device)
#     nn.init.xavier_uniform_(projection.weight)
#     nn.init.zeros_(projection.bias)
#
#     with torch.no_grad():
#         for index, sequence in tqdm(enumerate(X_input[sequence_name]),
#                                     desc='one batch for infer time',
#                                     total=len(X_input[sequence_name])):
#             inputs = tokenizer(sequence, return_tensors="pt").to(device)
#             outputs = model(**inputs, output_hidden_states=True)  # 必须返回隐藏层
#
#             tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'].squeeze())
#             eos_position = tokens.index(tokenizer.eos_token) if tokenizer.eos_token in tokens else len(tokens) - 1
#
#             last_hidden_state = outputs.hidden_states[-1]
#
#             last_cls_token = last_hidden_state[:, 0, :]
#             last_eos_token = last_hidden_state[:, eos_position, :]
#             last_mean_token = last_hidden_state[:, 1:eos_position, :].mean(dim=1)
#
#             features = {}
#
#             # 投影cls特征到2560维
#             cls_features = projection(last_cls_token).squeeze().tolist()
#             for i, feature in enumerate(cls_features):
#                 features[f"ESM2_cls{i}"] = feature
#
#             # 投影eos特征到2560维
#             eos_features = projection(last_eos_token).squeeze().tolist()
#             for i, feature in enumerate(eos_features):
#                 features[f"ESM2_eos{i}"] = feature
#
#             # 投影mean特征到2560维
#             mean_features = projection(last_mean_token).squeeze().tolist()
#             for i, feature in enumerate(mean_features):
#                 features[f"ESM2_mean{i}"] = feature
#
#             result = pd.DataFrame.from_dict(features, orient='index').T
#             result.index = [index]
#             X_outcome = pd.concat([X_outcome, result], axis=0)
#
#             del inputs, outputs
#             if device.type == 'cuda':
#                 torch.cuda.empty_cache()
#                 torch.cuda.synchronize()
#
#     return X_outcome
#
#
# # ========== Esm2LastHiddenFeatureExtractor类 ==========
# class Esm2LastHiddenFeatureExtractor:
#     def __init__(self, tokenizer, model, compute_cls=True, compute_eos=True, compute_mean=True, compute_segments=False,
#                  device_choose='auto'):
#         self.tokenizer = tokenizer
#         self.model = model
#         self.compute_cls = compute_cls
#         self.compute_eos = compute_eos
#         self.compute_mean = compute_mean
#         self.compute_segments = compute_segments
#
#         # 设备选择
#         if device_choose == 'auto':
#             self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         elif device_choose == 'cuda':
#             if torch.cuda.is_available():
#                 self.device = torch.device("cuda")
#             else:
#                 raise TypeError("CUDA is not available. Please check your GPU settings.")
#         elif device_choose == 'cpu':
#             self.device = torch.device("cpu")
#
#         # 自动适配模型维度：650M模型hidden_dim=1280 → 投影到2560
#         self.hidden_dim = self.model.config.hidden_size
#         self.target_dim = 2560
#         self.projection = nn.Linear(in_features=self.hidden_dim, out_features=self.target_dim).to(self.device)
#         # 权重初始化提升投影稳定性
#         nn.init.xavier_uniform_(self.projection.weight)
#         nn.init.zeros_(self.projection.bias)
#         self.model.eval()
#
#     def get_last_hidden_states(self, outputs):
#         last_hidden_state = outputs.hidden_states[-1]
#         return last_hidden_state
#
#     def get_last_cls_token(self, last_hidden_state):
#         return last_hidden_state[:, 0, :]
#
#     def get_last_eos_token(self, last_hidden_state, eos_position):
#         return last_hidden_state[:, eos_position, :]
#
#     def get_last_mean_token(self, last_hidden_state, eos_position):
#         return last_hidden_state[:, 1:eos_position, :].mean(dim=1)
#
#     def get_segment_mean_tokens(self, last_hidden_state, eos_position, num_segments=10):
#         seq_len = eos_position - 1
#         segment_size, remainder = divmod(seq_len, num_segments)
#         segment_means = []
#
#         start = 1
#         for i in range(num_segments):
#             end = start + segment_size + (1 if i < remainder else 0)
#
#             if end > start:
#                 segment_mean = last_hidden_state[:, start:end, :].mean(dim=1)
#             else:
#                 segment_mean = torch.zeros(last_hidden_state[:, start:start + 1, :].shape,
#                                            device=last_hidden_state.device)
#
#             segment_means.append(segment_mean.squeeze().tolist())
#             start = end
#
#         return segment_means
#
#     ##计算cls, eos, 氨基酸平均表征, 每1/10段氨基酸平均表征
#     def get_last_hidden_features_combine(self, X_input, sequence_name='sequence', batch_size=32):
#         X_input = X_input.reset_index(drop=True)
#         self.model.to(self.device)
#         sequence = X_input[sequence_name].tolist()
#
#         features_length = {}
#         columns = None
#         all_results = []
#         with torch.no_grad():
#             for i in tqdm(range(0, len(sequence), batch_size), desc='batches for inference'):
#                 batch_sequences = sequence[i:i + batch_size]
#                 inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True,
#                                         output_hidden_states=True).to(self.device)
#                 outputs = self.model(**inputs)
#
#                 for j in range(len(batch_sequences)):
#                     idx = i + j
#                     tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][j])
#                     eos_position = tokens.index(
#                         self.tokenizer.eos_token) if self.tokenizer.eos_token in tokens else len(batch_sequences[j])
#                     last_hidden_state = self.get_last_hidden_states(outputs)
#                     last_cls_token = self.get_last_cls_token(last_hidden_state[j:j + 1]) if self.compute_cls else None
#                     last_eos_token = self.get_last_eos_token(last_hidden_state[j:j + 1],
#                                                              eos_position) if self.compute_eos else None
#                     last_mean_token = self.get_last_mean_token(last_hidden_state[j:j + 1],
#                                                                eos_position) if self.compute_mean else None
#                     segment_means = self.get_segment_mean_tokens(last_hidden_state[j:j + 1],
#                                                                  eos_position) if self.compute_segments else None
#
#                     features = []
#                     if last_cls_token is not None:
#                         # 投影cls特征到2560维
#                         cls_features = self.projection(last_cls_token).squeeze().tolist()
#                         if 'cls' not in features_length:
#                             features_length['cls'] = len(cls_features)
#                         features.extend(cls_features)
#
#                     if last_eos_token is not None:
#                         # 投影eos特征到2560维
#                         eos_features = self.projection(last_eos_token).squeeze().tolist()
#                         if 'eos' not in features_length:
#                             features_length['eos'] = len(eos_features)
#                         features.extend(eos_features)
#
#                     if last_mean_token is not None:
#                         # 投影mean特征到2560维
#                         mean_features = self.projection(last_mean_token).squeeze().tolist()
#                         if 'mean' not in features_length:
#                             features_length['mean'] = len(mean_features)
#                         features.extend(mean_features)
#
#                     if segment_means is not None:
#                         for seg, segment_mean in enumerate(segment_means):
#                             # 投影segment特征到2560维
#                             segment_mean = self.projection(
#                                 torch.tensor(segment_mean, dtype=torch.float32).to(self.device)).cpu().tolist()
#                             features.extend(segment_mean)
#                             if f'segment{seg}_mean' not in features_length:
#                                 features_length[f'segment{seg}_mean'] = len(segment_mean)
#
#                     if columns is None:
#                         columns = []
#                         for feature_type, length in features_length.items():
#                             for k in range(length):
#                                 columns.append(f"ESM2_{feature_type}{k}")
#
#                     result = pd.DataFrame([features], columns=columns, index=[idx])
#                     all_results.append(result)
#
#                 del inputs, outputs
#                 if self.device.type == 'cuda':
#                     torch.cuda.empty_cache()
#                     torch.cuda.synchronize()
#
#         X_outcome = pd.concat(all_results, axis=0)
#         print(f'Features dimensions: {features_length}')
#         combined_result = pd.concat([X_input, X_outcome], axis=1)
#         return combined_result
#
#     def get_last_hidden_phosphorylation_position_feature(self, X_input, sequence_name='sequence',
#                                                          phosphorylation_positions='phosphorylation_positions',
#                                                          batch_size=32,
#                                                          update_progress=None):
#         X_input = X_input.reset_index(drop=True)
#
#         if update_progress is not None:
#             total_k_sites = len(X_input)
#             current_k = 0
#
#         self.model.to(self.device)
#         grouped_X_input = X_input.groupby(sequence_name)
#         sequence_to_indices = grouped_X_input.groups
#
#         # 特征列维度固定为2560
#         num_features = self.target_dim
#         columns = [f"ESM2_phospho_pos{k}" for k in range(num_features)]
#         X_outcome = pd.DataFrame(columns=columns)
#
#         with torch.no_grad():
#             for i in tqdm(range(0, len(grouped_X_input), batch_size), desc='batches for inference'):
#                 batch_sequences = list(islice(sequence_to_indices.keys(), i, i + batch_size))
#                 batch_grouped_sequences = {seq: X_input.loc[sequence_to_indices[seq]] for seq in batch_sequences}
#
#                 inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True,
#                                         output_hidden_states=True).to(self.device)
#                 outputs = self.model(**inputs)
#
#                 for j, sequence in enumerate(batch_sequences):
#                     sequence_indices = batch_grouped_sequences[sequence].index
#                     sequence_positions = batch_grouped_sequences[sequence][phosphorylation_positions].tolist()
#                     last_hidden_state = self.get_last_hidden_states(outputs)[j:j + 1]
#
#                     for idx, position in zip(sequence_indices, sequence_positions):
#                         position = int(position)
#                         position_feature = last_hidden_state[:, position, :]
#                         # 投影磷酸化位点特征到2560维
#                         position_feature = self.projection(position_feature).squeeze()
#                         features = position_feature.cpu().tolist()
#
#                         X_outcome.loc[idx] = features
#
#                         if update_progress is not None:
#                             current_k += 1
#                             update_progress(current_k, total_k_sites)
#
#                 del inputs, outputs
#                 if self.device.type == 'cuda':
#                     torch.cuda.empty_cache()
#                     torch.cuda.synchronize()
#
#         print(f"The dimension of the final phosphorylation features is: {X_outcome.shape[1]}")
#         combined_result = pd.concat([X_input, X_outcome], axis=1)
#         return combined_result
#
#     def get_amino_acid_representation(self, sequence, amino_acid, position):
#         self.model.to(self.device)
#
#         if sequence[position - 1] != amino_acid:
#             raise ValueError(f"The amino acid at position {position} is not {amino_acid}.")
#
#         inputs = self.tokenizer([sequence], return_tensors="pt", padding=True, output_hidden_states=True).to(
#             self.device)
#
#         with torch.no_grad():
#             outputs = self.model(**inputs)
#
#         last_hidden_state = self.get_last_hidden_states(outputs)
#         tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
#
#         token_position = position if amino_acid == tokens[position] else -1
#         if token_position == -1:
#             raise ValueError(f"The token for amino acid {amino_acid} could not be found in the tokenized sequence.")
#
#         # 投影氨基酸特征到2560维
#         amino_acid_features = self.projection(last_hidden_state[:, token_position, :].squeeze()).cpu().tolist()
#
#         feature_names = [f"ESM2_{k}" for k in range(len(amino_acid_features))]
#         amino_acid_features_df = pd.DataFrame(amino_acid_features, index=feature_names, columns=[amino_acid]).T
#
#         return amino_acid_features_df
#
#
# # ========== Esm2LayerHiddenFeatureExtractor类 ==========
# class Esm2LayerHiddenFeatureExtractor:
#     def __init__(self, tokenizer, model, layer_indicat, compute_cls=True, compute_eos=True, compute_mean=True,
#                  compute_segments=False, device_choose='auto'):
#         self.tokenizer = tokenizer
#         self.model = model
#         self.layer_indicat = layer_indicat
#         self.compute_cls = compute_cls
#         self.compute_eos = compute_eos
#         self.compute_mean = compute_mean
#         self.compute_segments = compute_segments
#
#         # 设备选择
#         if device_choose == 'auto':
#             self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#         elif device_choose == 'cuda':
#             if torch.cuda.is_available():
#                 self.device = torch.device("cuda")
#             else:
#                 raise TypeError("CUDA is not available. Please check your GPU settings.")
#         elif device_choose == 'cpu':
#             self.device = torch.device("cpu")
#
#         # 自动适配650M模型：1280→2560投影
#         self.hidden_dim = self.model.config.hidden_size
#         self.target_dim = 2560
#         self.projection = nn.Linear(in_features=self.hidden_dim, out_features=self.target_dim).to(self.device)
#         nn.init.xavier_uniform_(self.projection.weight)
#         nn.init.zeros_(self.projection.bias)
#         self.model.eval()
#
#     def get_layer_hidden_states(self, outputs):
#         layer_hidden_state = outputs.hidden_states[self.layer_indicat]
#         return layer_hidden_state
#
#     def get_layer_cls_token(self, layer_hidden_state):
#         return layer_hidden_state[:, 0, :]
#
#     def get_layer_eos_token(self, layer_hidden_state, eos_position):
#         return layer_hidden_state[:, eos_position, :]
#
#     def get_layer_mean_token(self, layer_hidden_state, eos_position):
#         return layer_hidden_state[:, 1:eos_position, :].mean(dim=1)
#
#     def get_segment_mean_tokens(self, layer_hidden_state, eos_position, num_segments=10):
#         seq_len = eos_position - 1
#         segment_size, remainder = divmod(seq_len, num_segments)
#         segment_means = []
#
#         start = 1
#         for i in range(num_segments):
#             end = start + segment_size + (1 if i < remainder else 0)
#
#             if end > start:
#                 segment_mean = layer_hidden_state[:, start:end, :].mean(dim=1)
#             else:
#                 segment_mean = torch.zeros(layer_hidden_state[:, start:start + 1, :].shape,
#                                            device=layer_hidden_state.device)
#
#             segment_means.append(segment_mean.squeeze().tolist())
#             start = end
#
#         return segment_means
#
#     ##计算cls, eos, 氨基酸平均表征, 每1/10段氨基酸平均表征
#     def get_layer_hidden_features_combine(self, X_input, sequence_name='sequence', batch_size=32):
#         X_input = X_input.reset_index(drop=True)
#         self.model.to(self.device)
#         sequence = X_input[sequence_name].tolist()
#
#         features_length = {}
#         columns = None
#         all_results = []
#         with torch.no_grad():
#             for i in tqdm(range(0, len(sequence), batch_size), desc='batches for inference'):
#                 batch_sequences = sequence[i:i + batch_size]
#                 inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True,
#                                         output_hidden_states=True).to(self.device)
#                 outputs = self.model(**inputs)
#
#                 for j in range(len(batch_sequences)):
#                     idx = i + j
#                     tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][j])
#                     eos_position = tokens.index(
#                         self.tokenizer.eos_token) if self.tokenizer.eos_token in tokens else len(batch_sequences[j])
#                     layer_hidden_state = self.get_layer_hidden_states(outputs)
#                     layer_cls_token = self.get_layer_cls_token(
#                         layer_hidden_state[j:j + 1]) if self.compute_cls else None
#                     layer_eos_token = self.get_layer_eos_token(layer_hidden_state[j:j + 1],
#                                                                eos_position) if self.compute_eos else None
#                     layer_mean_token = self.get_layer_mean_token(layer_hidden_state[j:j + 1],
#                                                                  eos_position) if self.compute_mean else None
#                     segment_means = self.get_segment_mean_tokens(layer_hidden_state[j:j + 1],
#                                                                  eos_position) if self.compute_segments else None
#
#                     features = []
#                     if layer_cls_token is not None:
#                         # 投影cls特征到2560维
#                         cls_features = self.projection(layer_cls_token).squeeze().tolist()
#                         if 'cls' not in features_length:
#                             features_length['cls'] = len(cls_features)
#                         features.extend(cls_features)
#
#                     if layer_eos_token is not None:
#                         # 投影eos特征到2560维
#                         eos_features = self.projection(layer_eos_token).squeeze().tolist()
#                         if 'eos' not in features_length:
#                             features_length['eos'] = len(eos_features)
#                         features.extend(eos_features)
#
#                     if layer_mean_token is not None:
#                         # 投影mean特征到2560维
#                         mean_features = self.projection(layer_mean_token).squeeze().tolist()
#                         if 'mean' not in features_length:
#                             features_length['mean'] = len(mean_features)
#                         features.extend(mean_features)
#
#                     if segment_means is not None:
#                         for seg, segment_mean in enumerate(segment_means):
#                             # 投影segment特征到2560维
#                             segment_mean = self.projection(
#                                 torch.tensor(segment_mean, dtype=torch.float32).to(self.device)).cpu().tolist()
#                             features.extend(segment_mean)
#                             if f'segment{seg}_mean' not in features_length:
#                                 features_length[f'segment{seg}_mean'] = len(segment_mean)
#
#                     if columns is None:
#                         columns = []
#                         for feature_type, length in features_length.items():
#                             for k in range(length):
#                                 columns.append(f"ESM2_{feature_type}{k}")
#
#                     result = pd.DataFrame([features], columns=columns, index=[idx])
#                     all_results.append(result)
#
#                 del inputs, outputs
#                 if self.device.type == 'cuda':
#                     torch.cuda.empty_cache()
#                     torch.cuda.synchronize()
#
#         X_outcome = pd.concat(all_results, axis=0)
#         print(f'Features dimensions: {features_length}')
#         combined_result = pd.concat([X_input, X_outcome], axis=1)
#         return combined_result
#
#     ##计算磷酸化表征
#     def get_layer_hidden_phosphorylation_position_feature(self, X_input, sequence_name='sequence',
#                                                           phosphorylation_positions='phosphorylation_positions',
#                                                           batch_size=32, update_progress=None):
#         X_input = X_input.reset_index(drop=True)
#         self.model.to(self.device)
#
#         # 修复进度更新变量作用域
#         current_k = 0
#         total_k_sites = len(X_input) if update_progress is not None else 0
#
#         grouped_X_input = X_input.groupby(sequence_name)
#         sequence_to_indices = grouped_X_input.groups
#
#         # 特征列维度固定为2560
#         num_features = self.target_dim
#         columns = [f"ESM2_phospho_pos{k}" for k in range(num_features)]
#         X_outcome = pd.DataFrame(columns=columns)
#
#         with torch.no_grad():
#             for i in tqdm(range(0, len(grouped_X_input), batch_size), desc='batches for inference'):
#                 batch_sequences = list(islice(sequence_to_indices.keys(), i, i + batch_size))
#                 batch_grouped_sequences = {seq: X_input.loc[sequence_to_indices[seq]] for seq in batch_sequences}
#
#                 inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True,
#                                         output_hidden_states=True).to(self.device)
#                 outputs = self.model(**inputs)
#
#                 for j, sequence in enumerate(batch_sequences):
#                     sequence_indices = batch_grouped_sequences[sequence].index
#                     sequence_positions = batch_grouped_sequences[sequence][phosphorylation_positions].tolist()
#                     layer_hidden_state = self.get_layer_hidden_states(outputs)[j:j + 1]
#
#                     for idx, position in zip(sequence_indices, sequence_positions):
#                         position = int(position)
#                         position_feature = layer_hidden_state[:, position, :]
#                         # 投影磷酸化位点特征到2560维
#                         position_feature = self.projection(position_feature).squeeze()
#                         features = position_feature.cpu().tolist()
#
#                         X_outcome.loc[idx] = features
#
#                         if update_progress is not None:
#                             current_k += 1
#                             update_progress(current_k, total_k_sites)
#
#                 del inputs, outputs
#                 if self.device.type == 'cuda':
#                     torch.cuda.empty_cache()
#                     torch.cuda.synchronize()
#
#         print(f"The dimension of the final phosphorylation features is: {X_outcome.shape[1]}")
#         combined_result = pd.concat([X_input, X_outcome], axis=1)
#         return combined_result
#
#     def get_amino_acid_representation(self, sequence, amino_acid, position):
#         self.model.to(self.device)
#
#         if sequence[position - 1] != amino_acid:
#             raise ValueError(f"The amino acid at position {position} is not {amino_acid}.")
#
#         inputs = self.tokenizer([sequence], return_tensors="pt", padding=True, output_hidden_states=True).to(
#             self.device)
#
#         with torch.no_grad():
#             outputs = self.model(**inputs)
#
#         layer_hidden_state = self.get_layer_hidden_states(outputs)
#         tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
#
#         token_position = position if amino_acid == tokens[position] else -1
#         if token_position == -1:
#             raise ValueError(f"The token for amino acid {amino_acid} could not be found in the tokenized sequence.")
#
#         # 投影氨基酸特征到2560维
#         amino_acid_features = self.projection(layer_hidden_state[:, token_position, :].squeeze()).cpu().tolist()
#
#         feature_names = [f"ESM2_{k}" for k in range(len(amino_acid_features))]
#         amino_acid_features_df = pd.DataFrame(amino_acid_features, index=feature_names, columns=[amino_acid]).T
#
#         return amino_acid_features_df
#
#
# # ========== 工具函数 ==========
# def NetPhos_classic_txt_DataFrame(pattern, data):
#     seq_lines = re.findall(pattern, data)
#     split_lines = [line.split() for line in seq_lines]
#     split_lines = [line[1:] for line in split_lines]
#     filtered_split_lines = [line for line in split_lines if len(line) == 7]
#
#     column_names = ['Sequence', 'position', 'x', 'Context', 'Score', 'Kinase', 'Answer']
#     df = pd.DataFrame(filtered_split_lines, columns=column_names)
#     df['Score'] = df['Score'].astype(float)
#
#     return df
#
#
# def phospho_feature_sim_cosine_weighted_average(dim, df_cls, df_phospho):
#     if not df_phospho.index.isin(df_cls.index).all():
#         raise ValueError("Protein_id in df_phospho is not matched with df_cls.")
#
#     df = pd.merge(df_cls, df_phospho, how='inner', left_index=True, right_index=True)
#     array_cls = df.iloc[:, :dim].values
#     array_phospho = df.iloc[:, dim:2 * dim].values
#
#     epsilon = 1e-10
#     array_cls[np.where(~array_cls.any(axis=1))[0]] += epsilon
#     array_phospho[np.where(~array_phospho.any(axis=1))[0]] += epsilon
#
#     similarity = np.sum(array_cls * array_phospho, axis=1) / (
#             np.linalg.norm(array_cls, axis=1) * np.linalg.norm(array_phospho, axis=1))
#     df['similarity'] = similarity
#
#     array_weighted_features = df['similarity'].values[:, None] * array_phospho
#     weighted_features_df = pd.DataFrame(array_weighted_features, columns=[f'weighted{i}' for i in range(dim)],
#                                         index=df.index)
#     df = pd.concat([df, weighted_features_df], axis=1)
#
#     total_weights = df['similarity'].abs().groupby(df.index).sum()
#     grouped = df.groupby(df.index).agg({**{f'weighted{i}': 'sum' for i in range(dim)}})
#
#     average_features = {f'pho_average{i}': grouped[f'weighted{i}'] / total_weights for i in range(dim)}
#     average_df = pd.DataFrame(average_features)
#     grouped = pd.concat([grouped, average_df], axis=1)
#
#     df_cls = pd.merge(df_cls, grouped[[f'pho_average{i}' for i in range(dim)]], how='left', left_index=True,
#                       right_index=True)
#     if df_cls.isnull().any().any():
#         df_cls = df_cls.fillna(0)
#
#     return df_cls
#
#
# def phospho_feature_sim_cosine_weighted_average_test(dim, df_cls, df_phospho):
#     df = pd.merge(df_cls, df_phospho, how='inner', left_index=True, right_index=True)
#
#     similarity = np.sum(df_cls.to_numpy() * df_phospho.to_numpy(), axis=1) / (
#             np.linalg.norm(df_cls.to_numpy(), axis=1) * np.linalg.norm(df_phospho.to_numpy(), axis=1))
#     df['similarity'] = similarity
#
#     total_weights = df['similarity'].abs().groupby(df.index).sum()
#     weighted_features = df_phospho.copy()
#     weighted_features.columns = [f'weighted{i}' for i in range(dim)]
#
#     df['weight'] = df['similarity'] / total_weights
#     weights_matrix = np.repeat(df['weight'].values[:, np.newaxis], dim, axis=1)
#
#     average_total = weighted_features.multiply(weights_matrix, axis=0)
#     average_total_final = average_total.sum(axis=0)
#
#     return average_total_final


import pandas as pd
from packaging import version
import warnings
import numpy as np
from itertools import islice

try:
    import torch

    if version.parse(torch.__version__) < version.parse('1.12.1'):
        warnings.warn("Your torch version is older than 1.12.1 and may not operate correctly.")
except ImportError:
    warnings.warn("Torch not found. Some functions will not be available.")

# Check if tqdm is installed and its version
try:
    import tqdm

    if version.parse(tqdm.__version__) < version.parse('4.63.0'):
        warnings.warn("Your tqdm version is older than 4.63.0 and may not operate correctly.")
    from tqdm import tqdm
except ImportError:
    warnings.warn("tqdm is not installed. Some features may not work as expected.")

# Check if re is installed and its version
try:
    import re

    if version.parse(re.__version__) < version.parse('2.2.1'):
        warnings.warn("Your re version is older than 2.2.1 and may not operate correctly.")
except ImportError:
    warnings.warn("re is not installed. Some features may not work as expected.")

try:
    import sklearn

    if version.parse(sklearn.__version__) < version.parse('1.0.2'):
        warnings.warn("Your sklearn version is older than 1.0.2 and may not operate correctly.")
    from sklearn.metrics.pairwise import cosine_similarity
except ImportError:
    warnings.warn("Sklearn not found. Some functions will not be available.")


##一个蛋白一个蛋白计算cls, eos, 氨基酸平均表征
def get_last_hidden_features_single(X_input, tokenizer, model, sequence_name='sequence', device_choose='auto'):
    X_input = X_input.reset_index(drop=True)
    X_outcome = pd.DataFrame()

    if device_choose == 'auto':
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif device_choose == 'cuda':
        if torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            raise TypeError("CUDA is not available. Please check your GPU settings.")

    elif device_choose == 'cpu':
        device = torch.device("cpu")

    model.to(device)
    with torch.no_grad():
        for index, sequence in tqdm(enumerate(X_input[sequence_name]),
                                    desc='one batch for infer time',
                                    total=len(X_input[sequence_name])):
            inputs = tokenizer(sequence, return_tensors="pt").to(device)
            outputs = model(**inputs)

            tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'].squeeze())
            eos_position = tokens.index(tokenizer.eos_token) if tokenizer.eos_token in tokens else len(tokens) - 1

            last_hidden_state = outputs.hidden_states[-1]

            last_cls_token = last_hidden_state[:, 0, :]
            last_eos_token = last_hidden_state[:, eos_position, :]
            last_mean_token = last_hidden_state[:, 1:eos_position, :].mean(dim=1)

            features = {}

            cls_features = last_cls_token.squeeze().tolist()
            for i, feature in enumerate(cls_features):
                features[f"ESM2_cls{i}"] = feature

            eos_features = last_eos_token.squeeze().tolist()
            for i, feature in enumerate(eos_features):
                features[f"ESM2_eos{i}"] = feature

            mean_features = last_mean_token.squeeze().tolist()
            for i, feature in enumerate(mean_features):
                features[f"ESM2_mean{i}"] = feature

            result = pd.DataFrame.from_dict(features, orient='index').T
            result.index = [index]
            X_outcome = pd.concat([X_outcome, result], axis=0)

            del inputs, outputs
            # 仅在使用CUDA时清理和同步
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

    return X_outcome


class Esm2LastHiddenFeatureExtractor:
    def __init__(self, tokenizer, model, compute_cls=True, compute_eos=True, compute_mean=True, compute_segments=False,
                 device_choose='auto'):
        self.tokenizer = tokenizer
        self.model = model
        self.compute_cls = compute_cls
        self.compute_eos = compute_eos
        self.compute_mean = compute_mean
        self.compute_segments = compute_segments

        if device_choose == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        elif device_choose == 'cuda':
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                raise TypeError("CUDA is not available. Please check your GPU settings.")
        elif device_choose == 'cpu':
            self.device = torch.device("cpu")
        elif device_choose == 'mps':
            self.device = torch.device("mps")

    def get_last_hidden_states(self, outputs):
        last_hidden_state = outputs.hidden_states[-1]
        return last_hidden_state

    def get_last_cls_token(self, last_hidden_state):
        return last_hidden_state[:, 0, :]

    def get_last_eos_token(self, last_hidden_state, eos_position):
        return last_hidden_state[:, eos_position, :]

    def get_last_mean_token(self, last_hidden_state, eos_position):
        return last_hidden_state[:, 1:eos_position, :].mean(dim=1)

    def get_segment_mean_tokens(self, last_hidden_state, eos_position, num_segments=10):
        seq_len = eos_position - 1
        segment_size, remainder = divmod(seq_len, num_segments)
        segment_means = []

        start = 1
        for i in range(num_segments):
            end = start + segment_size + (1 if i < remainder else 0)

            if end > start:  # Check if the segment has amino acids
                segment_mean = last_hidden_state[:, start:end, :].mean(dim=1)
            else:  # If the segment is empty, create a zero tensor with the same dimensions as the hidden state
                segment_mean = torch.zeros(last_hidden_state[:, start:start + 1, :].shape,
                                           device=last_hidden_state.device)

            segment_means.append(segment_mean.squeeze().tolist())
            start = end

        return segment_means

    ##计算cls, eos, 氨基酸平均表征, 每1/10段氨基酸平均表征
    def get_last_hidden_features_combine(self, X_input, sequence_name='sequence', batch_size=32):
        X_input = X_input.reset_index(drop=True)

        self.model.to(self.device)
        sequence = X_input[sequence_name].tolist()

        features_length = {}  # save the length of different features
        columns = None  # initialize the column names
        all_results = []  # Store all batch results
        with torch.no_grad():
            for i in tqdm(range(0, len(sequence), batch_size), desc='batches for inference'):
                batch_sequences = sequence[i:i + batch_size]
                inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True).to(self.device)
                outputs = self.model(**inputs)

                for j in range(len(batch_sequences)):
                    idx = i + j
                    tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][j])
                    eos_position = tokens.index(
                        self.tokenizer.eos_token) if self.tokenizer.eos_token in tokens else len(batch_sequences[j])
                    last_hidden_state = self.get_last_hidden_states(outputs)
                    last_cls_token = self.get_last_cls_token(last_hidden_state[j:j + 1]) if self.compute_cls else None
                    last_eos_token = self.get_last_eos_token(last_hidden_state[j:j + 1],
                                                             eos_position) if self.compute_eos else None
                    last_mean_token = self.get_last_mean_token(last_hidden_state[j:j + 1],
                                                               eos_position) if self.compute_mean else None
                    segment_means = self.get_segment_mean_tokens(last_hidden_state[j:j + 1],
                                                                 eos_position) if self.compute_segments else None

                    # extract features and add them to DataFrame directly
                    features = []
                    if last_cls_token is not None:
                        cls_features = last_cls_token.squeeze().tolist()
                        if 'cls' not in features_length:
                            features_length['cls'] = len(cls_features)
                        features.extend(cls_features)

                    if last_eos_token is not None:
                        eos_features = last_eos_token.squeeze().tolist()
                        if 'eos' not in features_length:
                            features_length['eos'] = len(eos_features)
                        features.extend(eos_features)

                    if last_mean_token is not None:
                        mean_features = last_mean_token.squeeze().tolist()
                        if 'mean' not in features_length:
                            features_length['mean'] = len(mean_features)
                        features.extend(mean_features)

                    if segment_means is not None:
                        # In the new version, we keep each segment mean as a separate list
                        for seg, segment_mean in enumerate(segment_means):
                            features.extend(segment_mean)
                            if f'segment{seg}_mean' not in features_length:
                                features_length[f'segment{seg}_mean'] = len(segment_mean)

                    # create the column names only for the first item
                    if columns is None:
                        columns = []
                        for feature_type, length in features_length.items():
                            for k in range(length):
                                columns.append(f"ESM2_{feature_type}{k}")

                    # Create DataFrame for this batch
                    result = pd.DataFrame([features], columns=columns, index=[idx])
                    all_results.append(result)

                del inputs, outputs

                # 仅在使用CUDA时清理和同步
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()

        # Combine all batch results outside the loop
        X_outcome = pd.concat(all_results, axis=0)

        print(f'Features dimensions: {features_length}')

        # Combine X_input and X_outcome along axis 1
        combined_result = pd.concat([X_input, X_outcome], axis=1)
        return combined_result

    def get_last_hidden_phosphorylation_position_feature(self, X_input, sequence_name='sequence',
                                                         phosphorylation_positions='phosphorylation_positions',
                                                         batch_size=32,
                                                         update_progress=None):  # ✅ 参数加上 update_progress

        X_input = X_input.reset_index(drop=True)  # ✅ 正确：函数体内部

        if update_progress is not None:  # ✅ 正确：也是函数体内部
            total_k_sites = len(X_input)
            current_k = 0

        self.model.to(self.device)

        # Group X_input by sequence
        grouped_X_input = X_input.groupby(sequence_name)
        sequence_to_indices = grouped_X_input.groups

        # Pre-compute the number of features
        num_features = self.model.config.hidden_size
        columns = [f"ESM2_phospho_pos{k}" for k in range(num_features)]

        # Create an empty DataFrame with the column names
        X_outcome = pd.DataFrame(columns=columns)

        with torch.no_grad():
            for i in tqdm(range(0, len(grouped_X_input), batch_size), desc='batches for inference'):
                batch_sequences = list(islice(sequence_to_indices.keys(), i, i + batch_size))
                batch_grouped_sequences = {seq: X_input.loc[sequence_to_indices[seq]] for seq in batch_sequences}

                # Get the unique sequences in the batch
                inputs = self.tokenizer(batch_sequences, return_tensors="pt", padding=True).to(self.device)
                outputs = self.model(**inputs)

                for j, sequence in enumerate(batch_sequences):
                    sequence_indices = batch_grouped_sequences[sequence].index
                    sequence_positions = batch_grouped_sequences[sequence][phosphorylation_positions].tolist()
                    last_hidden_state = self.get_last_hidden_states(outputs)[j:j + 1]

                    for idx, position in zip(sequence_indices, sequence_positions):
                        position = int(position)  # Make sure position is an integer
                        position_feature = last_hidden_state[:, position,
                                           :]  # Removed +1 since the sequence starts from 1, and consider removing the cls token
                        features = position_feature.squeeze().tolist()

                        # Add the new row to the DataFrame
                        X_outcome.loc[idx] = features

                        if update_progress is not None:
                            current_k += 1
                            update_progress(current_k, total_k_sites)

                del inputs, outputs
                # 仅在使用CUDA时清理和同步
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                elif self.device.type == 'mps':
                    torch.mps.empty_cache()

        # Print the dimension of the final phosphorylation features
        print(f"The dimension of the final phosphorylation features is: {X_outcome.shape[1]}")

        # Combine X_input and X_outcome along axis 1
        combined_result = pd.concat([X_input, X_outcome], axis=1)
        return combined_result

    def get_amino_acid_representation(self, sequence, amino_acid, position):
        # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        # Check if the amino acid at the given position matches the input
        if sequence[position - 1] != amino_acid:
            raise ValueError(f"The amino acid at position {position} is not {amino_acid}.")

        # Convert the sequence to input tensors
        inputs = self.tokenizer([sequence], return_tensors="pt", padding=True).to(self.device)

        # Get the model outputs
        with torch.no_grad():
            outputs = self.model(**inputs)

        # Get the last hidden state
        last_hidden_state = self.get_last_hidden_states(outputs)

        # Get the tokens from the input ids
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

        # Get the position of the amino acid token in the tokens list
        # We add 1 to the position to account for the CLS token at the start
        token_position = position if amino_acid == tokens[position] else -1

        if token_position == -1:
            raise ValueError(f"The token for amino acid {amino_acid} could not be found in the tokenized sequence.")

        # Get the feature vector for the amino acid
        amino_acid_features = last_hidden_state[:, token_position, :].squeeze().tolist()

        # Get the feature vector for the amino acid
        amino_acid_features = last_hidden_state[:, token_position, :].squeeze().tolist()

        # Prepare the DataFrame
        feature_names = [f"ESM2_{k}" for k in range(len(amino_acid_features))]
        amino_acid_features_df = pd.DataFrame(amino_acid_features, index=feature_names, columns=[amino_acid]).T

        return amino_acid_features_df



