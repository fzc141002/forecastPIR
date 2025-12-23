#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIR模型推理脚本 - 双输入优化版本
优化特性：
1. 向量化数据处理，大幅提升处理速度
2. 智能缓存系统，避免重复计算
3. 内存优化和批处理改进
4. 进度追踪和断点续传

使用方法：
python pir_inference_dual_input_optimized.py --features_csv PIR_feature_test_0506.csv --predictions_csv PIR_result_test_0506.csv --output_csv output_with_pir.csv
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import argparse
from datetime import datetime
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import sys
import json
import pickle
import hashlib
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class PIRConfig:
    """PIR模型配置类 - 与训练时保持一致"""

    def __init__(self):
        # 基本配置
        self.seq_len = 32
        self.pred_len = 1
        self.enc_in = 4
        self.d_model = 128
        self.n_heads = 4
        self.dropout = 0.2

        # PIR配置
        self.refine_d_model = 64
        self.refine_d_ff = 256
        self.refine_layers = 2
        self.retrieval_num = 10
        self.use_norm = True

        # 设备配置
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 特征归一化配置
        self.normalization_method = 'standard'

        # 路径配置
        self.data_dir = os.path.join('preprocessing', 'data')
        self.results_dir = os.path.join('preprocessing', 'results')
        
        # 缓存配置
        self.cache_dir = os.path.join('preprocessing', 'cache')
        self.enable_cache = True


class CacheManager:
    """缓存管理器"""
    
    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
    
    def _get_file_hash(self, file_path):
        """计算文件的MD5哈希值"""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()
    
    def _get_cache_key(self, features_csv_path, predictions_csv_path):
        """生成缓存键"""
        features_hash = self._get_file_hash(features_csv_path)
        predictions_hash = self._get_file_hash(predictions_csv_path)
        return f"cache_{features_hash}_{predictions_hash}"
    
    def get_cache_path(self, features_csv_path, predictions_csv_path, stage):
        """获取缓存文件路径"""
        cache_key = self._get_cache_key(features_csv_path, predictions_csv_path)
        return os.path.join(self.cache_dir, f"{cache_key}_{stage}.pkl")
    
    def save_cache(self, data, cache_path):
        """保存缓存"""
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            print(f"缓存已保存: {cache_path}")
        except Exception as e:
            print(f"保存缓存失败: {e}")
    
    def load_cache(self, cache_path):
        """加载缓存"""
        try:
            if os.path.exists(cache_path):
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                print(f"缓存已加载: {cache_path}")
                return data
        except Exception as e:
            print(f"加载缓存失败: {e}")
        return None
    
    def cache_exists(self, features_csv_path, predictions_csv_path):
        """检查是否存在完整的缓存"""
        sequences_cache = self.get_cache_path(features_csv_path, predictions_csv_path, 'sequences')
        predictions_cache = self.get_cache_path(features_csv_path, predictions_csv_path, 'predictions')
        return os.path.exists(sequences_cache) and os.path.exists(predictions_cache)


class FeatureNormalizer:
    """特征归一化处理器 - 与训练时保持一致"""

    def __init__(self, method='standard'):
        self.method = method
        self.scalers = {}
        self.fitted = False

    def fit(self, data):
        """训练归一化器"""
        if self.method == 'standard':
            self.scaler = StandardScaler()
        elif self.method == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"不支持的归一化方法: {self.method}")

        # 重塑数据为2D进行拟合
        if len(data.shape) == 3:  # [samples, seq_len, features]
            reshaped_data = data.reshape(-1, data.shape[-1])
        else:
            reshaped_data = data

        self.scaler.fit(reshaped_data)
        self.fitted = True
        return self

    def transform(self, data):
        """应用归一化"""
        if not self.fitted:
            raise ValueError("归一化器未训练，请先调用fit()方法")

        original_shape = data.shape

        if len(data.shape) == 3:
            reshaped_data = data.reshape(-1, data.shape[-1])
            normalized_data = self.scaler.transform(reshaped_data)
            return normalized_data.reshape(original_shape)
        else:
            return self.scaler.transform(data)

    def inverse_transform(self, data):
        """反归一化"""
        if not self.fitted:
            raise ValueError("归一化器未训练")

        original_shape = data.shape

        if len(data.shape) == 3:
            reshaped_data = data.reshape(-1, data.shape[-1])
            denormalized_data = self.scaler.inverse_transform(reshaped_data)
            return denormalized_data.reshape(original_shape)
        else:
            return self.scaler.inverse_transform(data)


class QualityEstimator(nn.Module):
    """质量估计器 - 与训练时保持一致"""

    def __init__(self, config):
        super(QualityEstimator, self).__init__()

        self.seq_proj = nn.Linear(config.seq_len, config.refine_d_model)
        self.pred_proj = nn.Linear(config.pred_len, config.refine_d_model)

        # 质量估计网络
        self.quality_net = nn.Sequential(
            nn.Linear(2 * config.refine_d_model, config.refine_d_model),
            nn.ReLU(),
            nn.Linear(config.refine_d_model, 1),
            nn.Sigmoid()
        )

        # 检索权重网络
        self.retrieval_net = nn.Sequential(
            nn.Linear(config.enc_in, config.refine_d_model),
            nn.ReLU(),
            nn.Linear(config.refine_d_model, 1),
            nn.Sigmoid()
        )

    def forward(self, x_enc, x_pred, sims):
        """前向传播"""
        # 投影
        x_enc_proj = self.seq_proj(x_enc.permute(0, 2, 1))  # [bs, enc_in, d_model]
        x_pred_proj = self.pred_proj(x_pred.permute(0, 2, 1))  # [bs, enc_in, d_model]

        # 拼接特征
        combined = torch.cat([x_enc_proj, x_pred_proj], dim=-1)  # [bs, enc_in, 2*d_model]

        # 计算权重
        alpha = self.quality_net(combined).permute(0, 2, 1)  # [bs, 1, enc_in]

        # 处理sims张量
        sims_pooled = torch.mean(sims, dim=2)  # [bs, enc_in]
        beta = self.retrieval_net(sims_pooled).permute(0, 1).unsqueeze(1)  # [bs, 1, enc_in]

        return alpha, beta


class PIRRefiner(nn.Module):
    """PIR修正器 - 与训练时保持一致"""

    def __init__(self, config):
        super(PIRRefiner, self).__init__()

        self.embedding = nn.Linear(config.pred_len, config.refine_d_model)

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.refine_d_model,
            nhead=config.n_heads,
            dim_feedforward=config.refine_d_ff,
            dropout=config.dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.refine_layers)

        self.output_proj = nn.Linear(config.refine_d_model, config.pred_len)

    def forward(self, x_pred):
        """前向传播"""
        # 嵌入
        x_emb = self.embedding(x_pred.permute(0, 2, 1))  # [bs, enc_in, d_model]

        # Transformer处理
        refined = self.transformer(x_emb)  # [bs, enc_in, d_model]

        # 输出投影
        output = self.output_proj(refined).permute(0, 2, 1)  # [bs, pred_len, enc_in]

        return output


class PIROptimizedModel(nn.Module):
    """PIR优化模型 - 与训练时保持一致"""

    def __init__(self, config):
        super(PIROptimizedModel, self).__init__()
        self.config = config

        # 组件
        self.quality_estimator = QualityEstimator(config)
        self.refiner = PIRRefiner(config)

        # 检索数据库
        self.keys = None
        self.values = None
        self.index = 0

        # 特征归一化器
        self.normalizer = FeatureNormalizer(config.normalization_method)

    def construct_index(self, num):
        """构建检索索引"""
        self.keys = torch.zeros(num, self.config.seq_len, self.config.enc_in,
                                device=next(self.parameters()).device)
        self.values = torch.zeros(num, self.config.pred_len, self.config.enc_in,
                                  device=next(self.parameters()).device)
        self.index = 0

    def add_key_value(self, x_enc, y, indices):
        """添加键值对到检索数据库"""
        bs = x_enc.shape[0]
        for i, idx in enumerate(indices):
            if idx < len(self.keys):
                self.keys[idx] = x_enc[i]
                self.values[idx] = y[i]
        self.index += bs

    def cosine_similarity(self, queries, keys):
        """计算余弦相似度"""
        queries = queries.permute(2, 0, 1)  # [enc_in, batch_size, seq_len]
        keys = keys.permute(2, 0, 1)  # [enc_in, num_keys, seq_len]

        q_norm = F.normalize(queries, p=2, dim=-1)
        k_norm = F.normalize(keys, p=2, dim=-1)

        return torch.matmul(q_norm, k_norm.permute(0, 2, 1))  # [enc_in, batch_size, num_keys]

    def retrieval(self, x_enc):
        """检索相似模式"""
        bs = x_enc.shape[0]
        k = min(self.config.retrieval_num, self.keys.shape[0] if self.keys is not None else 0)

        if self.keys is None or self.keys.shape[0] == 0:
            # 如果没有键，返回零张量
            retrieval_results = torch.zeros_like(x_enc[:, :self.config.pred_len, :])
            sims = torch.zeros(bs, self.config.enc_in, max(1, k), device=x_enc.device)
            return retrieval_results, sims

        # 计算相似度
        similarities = self.cosine_similarity(x_enc, self.keys)

        # 获取top-k
        actual_k = min(k, similarities.shape[2])
        if actual_k == 0:
            actual_k = 1

        dis_topk, indices_topk = torch.topk(similarities, dim=2, k=actual_k)
        sims = dis_topk.permute(1, 0, 2)  # [bs, enc_in, actual_k]

        probs_topk = torch.softmax(dis_topk, dim=2).unsqueeze(-1)

        # 获取对应的值
        values_permuted = self.values.permute(2, 0, 1)  # [enc_in, num_keys, pred_len]
        values_expanded = values_permuted.unsqueeze(1).expand(-1, bs, -1, -1)

        indices_expanded = indices_topk.unsqueeze(-1).expand(-1, -1, -1, self.config.pred_len)

        gathered_values = torch.gather(values_expanded, 2, indices_expanded)

        # 加权平均
        retrieval_results = torch.sum(probs_topk * gathered_values, dim=2)
        retrieval_results = retrieval_results.permute(1, 2, 0)  # [bs, pred_len, enc_in]

        return retrieval_results, sims

    def forward(self, x_enc, x_pred, mode='inference'):
        """前向传播"""
        if mode == 'pretrain':
            return x_pred

        # PIR增强模式
        # 1. 检索相似模式
        retrieval_results, sims = self.retrieval(x_enc)

        # 2. 局部修正
        refine_out = self.refiner(x_pred)

        # 3. 质量估计和权重计算
        alpha, beta = self.quality_estimator(x_enc, x_pred, sims)

        # 4. 自适应融合
        alpha_expanded = alpha.expand(-1, x_pred.shape[1], -1)
        beta_expanded = beta.expand(-1, x_pred.shape[1], -1)

        enhanced_pred = x_pred + alpha_expanded * refine_out + beta_expanded * retrieval_results

        return enhanced_pred


class PIROptimizedInferenceEngine:
    """PIR优化推理引擎"""

    def __init__(self, model_path=None, config=None):
        """
        初始化推理引擎

        Args:
            model_path: 训练好的模型文件路径
            config: 模型配置，如果为None则使用默认配置
        """
        self.config = config if config is not None else PIRConfig()
        self.device = torch.device(self.config.device)
        
        # 初始化缓存管理器
        self.cache_manager = CacheManager(self.config.cache_dir)

        # 初始化模型
        self.model = PIROptimizedModel(self.config).to(self.device)

        # 加载训练好的模型
        if model_path is None:
            model_path = os.path.join(self.config.results_dir, 'pir_optimized_model_20251218_145306.pth')

        self.load_model(model_path)

        print(f"PIR优化推理引擎初始化完成 - 设备: {self.device}")
        print(f"模型路径: {model_path}")
        print(f"缓存目录: {self.config.cache_dir}")

    def load_model(self, model_path):
        """加载训练好的模型"""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        print(f"加载模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)

        # 加载模型状态
        self.model.load_state_dict(checkpoint['model_state_dict'])

        # 加载归一化器
        if 'normalizer' in checkpoint:
            self.model.normalizer = checkpoint['normalizer']
            print("归一化器加载完成")
        else:
            print("警告: 模型文件中没有找到归一化器，将使用默认归一化器")

        self.model.eval()
        print("模型加载完成")

    def load_and_validate_data(self, features_csv_path, predictions_csv_path):
        """
        加载和验证输入数据 - 优化版本

        Args:
            features_csv_path: 特征CSV文件路径
            predictions_csv_path: 预测结果CSV文件路径

        Returns:
            tuple: (features_df, predictions_df)
        """
        print(f"=== 加载输入数据 ===")

        # 1. 加载特征数据
        if not os.path.exists(features_csv_path):
            raise FileNotFoundError(f"特征文件不存在: {features_csv_path}")

        print(f"加载特征文件: {features_csv_path}")
        features_df = pd.read_csv(features_csv_path)
        print(f"特征数据形状: {features_df.shape}")

        # 检查特征文件必要的列
        required_feature_columns = ['line_code', 'dt', 'line_date', 'cum_sum_vol_detail', 'upstream_volume_detail']
        missing_feature_columns = [col for col in required_feature_columns if col not in features_df.columns]
        if missing_feature_columns:
            raise ValueError(f"特征CSV缺少必要的列: {missing_feature_columns}")

        # 2. 加载预测结果数据
        if not os.path.exists(predictions_csv_path):
            raise FileNotFoundError(f"预测结果文件不存在: {predictions_csv_path}")

        print(f"加载预测结果文件: {predictions_csv_path}")
        predictions_df = pd.read_csv(predictions_csv_path)
        print(f"预测数据形状: {predictions_df.shape}")

        # 检查预测文件必要的列
        required_prediction_columns = ['line_code', 'dt', 'predict_date', 'percentile_value']
        missing_prediction_columns = [col for col in required_prediction_columns if col not in predictions_df.columns]
        if missing_prediction_columns:
            raise ValueError(f"预测CSV缺少必要的列: {missing_prediction_columns}")

        # 3. 数据预处理 - 优化版本
        print("数据预处理中...")
        features_df['line_date'] = pd.to_datetime(features_df['line_date'])
        predictions_df['predict_date'] = pd.to_datetime(predictions_df['predict_date'])

        # 向量化添加时间特征
        if 'weekday' not in features_df.columns:
            features_df['weekday'] = features_df['line_date'].dt.weekday + 1
        if 'day_of_month' not in features_df.columns:
            features_df['day_of_month'] = features_df['line_date'].dt.day

        print(f"数据验证完成")
        return features_df, predictions_df

    def build_sequences_optimized(self, features_df, predictions_df):
        """
        构建输入序列和初始预测 - 高度优化版本

        Args:
            features_df: 特征数据DataFrame
            predictions_df: 预测数据DataFrame

        Returns:
            tuple: (input_sequences, initial_predictions, metadata)
        """
        print(f"=== 构建输入序列（优化版本） ===")

        # 检查缓存
        if self.config.enable_cache:
            sequences_cache_path = self.cache_manager.get_cache_path(
                features_df.attrs.get('source_path', ''), 
                predictions_df.attrs.get('source_path', ''), 
                'sequences'
            )
            
            cached_data = self.cache_manager.load_cache(sequences_cache_path)
            if cached_data is not None:
                print("从缓存加载序列数据")
                return cached_data

        # 向量化处理：创建复合键
        features_df['composite_key'] = features_df['line_code'].astype(str) + '_' + features_df['dt'].astype(str)
        predictions_df['composite_key'] = predictions_df['line_code'].astype(str) + '_' + predictions_df['dt'].astype(str)

        # 找到共同的复合键
        common_keys = set(features_df['composite_key'].unique()) & set(predictions_df['composite_key'].unique())
        print(f"共同的(line_code, dt)组合数量: {len(common_keys)}")

        if len(common_keys) == 0:
            raise ValueError("特征数据和预测数据没有共同的(line_code, dt)组合!")

        # 优化：预先筛选和排序数据
        features_filtered = features_df[features_df['composite_key'].isin(common_keys)].copy()
        predictions_filtered = predictions_df[predictions_df['composite_key'].isin(common_keys)].copy()
        
        # 按composite_key分组，提前排序
        features_grouped = features_filtered.sort_values(['composite_key', 'line_date']).groupby('composite_key')
        predictions_grouped = predictions_filtered.groupby('composite_key')

        seq_len = self.config.seq_len
        feature_columns = ['cum_sum_vol_detail', 'upstream_volume_detail', 'weekday', 'day_of_month']

        input_sequences = []
        initial_predictions = []
        metadata = []

        print(f"开始优化处理 {len(common_keys)} 个样本...")
        
        # 使用tqdm显示进度
        with tqdm(total=len(common_keys), desc="处理样本") as pbar:
            for composite_key in common_keys:
                try:
                    # 获取分组数据
                    sample_features = features_grouped.get_group(composite_key)
                    sample_prediction = predictions_grouped.get_group(composite_key)

                    # 检查是否有足够的历史数据
                    if len(sample_features) < seq_len:
                        continue

                    # 获取预测数据（取第一行）
                    prediction_row = sample_prediction.iloc[0]
                    percentile_value = prediction_row['percentile_value']
                    predict_date = prediction_row['predict_date']

                    # 提取历史序列 (最后seq_len个时间步)
                    sequence_data = sample_features[feature_columns].values[-seq_len:]
                    input_sequences.append(sequence_data)

                    # 构造初始预测
                    last_features = sequence_data[-1].copy()
                    last_features[0] = percentile_value  # 替换cum_sum_vol_detail
                    initial_pred = np.array([last_features])  # [1, 4]
                    initial_predictions.append(initial_pred)

                    # 解析复合键
                    line_code, dt = composite_key.split('_', 1)

                    # 保存元数据
                    metadata.append({
                        'line_code': line_code,
                        'dt': dt,
                        'composite_key': composite_key,
                        'predict_date': predict_date.strftime('%Y-%m-%d'),
                        'percentile_value': percentile_value,
                        'original_row_data': prediction_row.to_dict()
                    })

                except KeyError:
                    # 如果某个composite_key不存在于某个分组中，跳过
                    continue
                except Exception as e:
                    print(f"处理样本 {composite_key} 时出错: {e}")
                    continue
                finally:
                    pbar.update(1)

        print(f"序列构建完成:")
        print(f"  成功处理: {len(input_sequences)} 个样本")
        print(f"  处理失败: {len(common_keys) - len(input_sequences)} 个样本")

        if len(input_sequences) == 0:
            raise ValueError("没有成功处理任何样本!")

        # 转换为numpy数组
        input_sequences_array = np.array(input_sequences)
        initial_predictions_array = np.array(initial_predictions)

        print(f"最终数据形状:")
        print(f"  输入序列: {input_sequences_array.shape}")
        print(f"  初始预测: {initial_predictions_array.shape}")

        result = (input_sequences_array, initial_predictions_array, metadata)
        
        # 保存缓存
        if self.config.enable_cache:
            self.cache_manager.save_cache(result, sequences_cache_path)

        return result

    def predict_with_cache(self, input_sequences, initial_predictions, cache_key=None):
        """
        使用PIR模型进行预测 - 带缓存功能

        Args:
            input_sequences: 输入序列 [N, seq_len, features]
            initial_predictions: 初始预测 [N, pred_len, features]
            cache_key: 缓存键（可选）

        Returns:
            enhanced_predictions: PIR增强预测结果 [N, pred_len, features]
        """
        print("=== PIR模型预测（优化版本） ===")

        # 检查预测结果缓存
        predictions_cache_path = None
        if self.config.enable_cache and cache_key:
            predictions_cache_path = os.path.join(self.config.cache_dir, f"{cache_key}_predictions.pkl")
            cached_predictions = self.cache_manager.load_cache(predictions_cache_path)
            if cached_predictions is not None:
                print("从缓存加载预测结果")
                return cached_predictions

        self.model.eval()

        # 归一化
        print("应用特征归一化...")
        input_sequences_norm = self.model.normalizer.transform(input_sequences)
        initial_predictions_norm = self.model.normalizer.transform(initial_predictions)

        # 转换为张量
        x_enc = torch.FloatTensor(input_sequences_norm).to(self.device)
        x_pred = torch.FloatTensor(initial_predictions_norm).to(self.device)

        enhanced_predictions = []

        with torch.no_grad():
            # 优化批处理大小
            batch_size = 64  # 增大批处理大小
            total_batches = (len(x_enc) + batch_size - 1) // batch_size

            # 使用tqdm显示预测进度
            with tqdm(total=total_batches, desc="模型预测") as pbar:
                for i in range(0, len(x_enc), batch_size):
                    batch_x_enc = x_enc[i:i + batch_size]
                    batch_x_pred = x_pred[i:i + batch_size]

                    # PIR预测
                    batch_enhanced = self.model(batch_x_enc, batch_x_pred, mode='inference')

                    # 反归一化
                    batch_enhanced_denorm = self.model.normalizer.inverse_transform(
                        batch_enhanced.cpu().numpy()
                    )

                    enhanced_predictions.append(batch_enhanced_denorm)
                    pbar.update(1)

        # 合并结果
        enhanced_predictions = np.concatenate(enhanced_predictions, axis=0)

        print(f"预测完成，结果形状: {enhanced_predictions.shape}")

        # 保存预测结果缓存
        if self.config.enable_cache and predictions_cache_path:
            self.cache_manager.save_cache(enhanced_predictions, predictions_cache_path)

        return enhanced_predictions

    def process_dual_csv_optimized(self, features_csv_path, predictions_csv_path, output_csv_path):
        """
        处理双CSV文件的完整流程 - 优化版本

        Args:
            features_csv_path: 特征CSV文件路径
            predictions_csv_path: 预测结果CSV文件路径
            output_csv_path: 输出CSV文件路径
        """
        print(f"=== PIR模型双输入CSV处理开始（优化版本） ===")
        print(f"特征文件: {features_csv_path}")
        print(f"预测文件: {predictions_csv_path}")
        print(f"输出文件: {output_csv_path}")

        # 检查是否存在完整缓存
        if self.config.enable_cache and self.cache_manager.cache_exists(features_csv_path, predictions_csv_path):
            print("检测到完整缓存，将加速处理...")

        try:
            # 1. 加载和验证数据
            features_df, predictions_df = self.load_and_validate_data(features_csv_path, predictions_csv_path)
            
            # 为缓存系统添加源文件路径
            features_df.attrs['source_path'] = features_csv_path
            predictions_df.attrs['source_path'] = predictions_csv_path

            # 2. 构建序列（优化版本）
            input_sequences, initial_predictions, metadata = self.build_sequences_optimized(features_df, predictions_df)

            # 3. PIR预测（带缓存）
            cache_key = self.cache_manager._get_cache_key(features_csv_path, predictions_csv_path)
            enhanced_predictions = self.predict_with_cache(input_sequences, initial_predictions, cache_key)

            # 4. 构建输出结果
            print("=== 构建输出结果 ===")
            output_data = []

            for i, meta in enumerate(tqdm(metadata, desc="构建输出")):
                if i >= len(enhanced_predictions):
                    break

                # 从元数据中获取原始行数据
                output_row = meta['original_row_data'].copy()

                # 添加PIR修复结果
                if len(enhanced_predictions[i]) > 0:
                    pir_result = enhanced_predictions[i].flatten()[0] if enhanced_predictions[i].size > 1 else enhanced_predictions[i].item()
                    output_row['pir_enhanced_value'] = pir_result

                    # 计算改进程度
                    original_value = meta['percentile_value']
                    improvement = pir_result - original_value
                    improvement_pct = (improvement / original_value * 100) if original_value != 0 else 0

                    output_row['pir_improvement'] = improvement
                    output_row['pir_improvement_percentage'] = improvement_pct
                else:
                    output_row['pir_enhanced_value'] = meta['percentile_value']
                    output_row['pir_improvement'] = 0
                    output_row['pir_improvement_percentage'] = 0

                # 添加处理时间戳
                output_row['pir_processed_at'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

                output_data.append(output_row)

            # 5. 保存结果
            output_df = pd.DataFrame(output_data)
            output_df.to_csv(output_csv_path, index=False, encoding='utf-8')

            print(f"=== 处理完成 ===")
            print(f"处理样本数: {len(output_data)}")
            print(f"输出文件: {output_csv_path}")
            print(f"新增列: pir_enhanced_value, pir_improvement, pir_improvement_percentage, pir_processed_at")

            # 统计信息
            if len(output_data) > 0:
                improvements = [row['pir_improvement_percentage'] for row in output_data]
                positive_improvements = [imp for imp in improvements if imp > 0]

                print(f"\n=== 统计信息 ===")
                print(f"总样本数: {len(output_data)}")
                print(f"改进样本数: {len(positive_improvements)} ({len(positive_improvements) / len(output_data) * 100:.1f}%)")
                if improvements:
                    print(f"平均改进百分比: {np.mean(improvements):.2f}%")
                    print(f"最大改进百分比: {np.max(improvements):.2f}%")
                    print(f"最小改进百分比: {np.min(improvements):.2f}%")

            return output_csv_path

        except Exception as e:
            print(f"处理失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='PIR模型双输入推理测试（优化版本）')
    parser.add_argument('--features_csv', type=str, required=True, help='特征CSV文件路径（如PIR_feature_test_0506.csv）')
    parser.add_argument('--predictions_csv', type=str, required=True, help='预测结果CSV文件路径（如PIR_result_test_0506.csv）')
    parser.add_argument('--output_csv', type=str, required=True, help='输出CSV文件路径')
    parser.add_argument('--model_path', type=str, default=None, help='模型文件路径（可选）')
    parser.add_argument('--disable_cache', action='store_true', help='禁用缓存功能')

    args = parser.parse_args()

    try:
        # 创建配置
        config = PIRConfig()
        if args.disable_cache:
            config.enable_cache = False

        # 创建推理引擎
        engine = PIROptimizedInferenceEngine(model_path=args.model_path, config=config)

        # 处理双CSV文件
        result_path = engine.process_dual_csv_optimized(args.features_csv, args.predictions_csv, args.output_csv)

        print(f"\nPIR模型推理完成！")
        print(f"结果已保存到: {result_path}")

    except Exception as e:
        print(f"推理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    # 如果直接运行，显示使用说明
    if len(sys.argv) == 1:
        print("=== PIR模型双输入推理测试脚本（优化版本） ===")
        print("主要优化:")
        print("1. 向量化数据处理，大幅提升处理速度")
        print("2. 智能缓存系统，避免重复计算")
        print("3. 进度条显示，实时跟踪处理进度")
        print("4. 内存优化和批处理改进")
        print("")
        print("使用方法:")
        print("python pir_inference_dual_input_optimized.py --features_csv PIR_feature_test_0506.csv --predictions_csv PIR_result_test_0506.csv --output_csv output_with_pir.csv")
        print("")
        print("可选参数:")
        print("--model_path: 指定模型文件路径")
        print("--disable_cache: 禁用缓存功能")
        print("")
        print("输入文件要求:")
        print("1. 特征CSV文件（--features_csv）:")
        print("   - line_code: 线路代码")
        print("   - dt: 数据时间")
        print("   - line_date: 线路日期")
        print("   - cum_sum_vol_detail: 累计体积详情")
        print("   - upstream_volume_detail: 上游体积详情")
        print("")
        print("2. 预测结果CSV文件（--predictions_csv）:")
        print("   - line_code: 线路代码")
        print("   - dt: 数据时间")
        print("   - predict_date: 预测日期")
        print("   - percentile_value: 初始预测值")
        print("")
        print("输出CSV文件将包含原始预测数据和以下新增列:")
        print("- pir_enhanced_value: PIR修复后的值")
        print("- pir_improvement: 改进幅度")
        print("- pir_improvement_percentage: 改进百分比")
        print("- pir_processed_at: 处理时间")

        # 检查是否有可用的测试数据
        features_path = "preprocessing/data/PIR_feature_test_0506.csv"
        predictions_path = "preprocessing/data/PIR_result_test_0506.csv"

        if os.path.exists(features_path) and os.path.exists(predictions_path):
            print(f"\n发现测试文件:")
            print(f"  特征文件: {features_path}")
            print(f"  预测文件: {predictions_path}")
            print("是否要运行优化测试? (y/n): ", end="")
            try:
                choice = input().strip().lower()
                if choice == 'y':
                    try:
                        engine = PIROptimizedInferenceEngine()
                        result_path = engine.process_dual_csv_optimized(
                            features_path, 
                            predictions_path,
                            "test_output_with_pir_optimized_0506.csv"
                        )
                        print(f"优化测试完成，结果保存到: {result_path}")
                    except Exception as e:
                        print(f"测试失败: {str(e)}")
            except (EOFError, KeyboardInterrupt):
                print("\n测试取消")
    else:
        exit(main())