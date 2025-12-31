#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIR优化模型 - 简化版本
专注于预测功能，移除冗余代码，添加特征归一化，优化输出格式

主要改进：
1. 代码简洁化，移除冗余日志和测试代码
2. 添加特征归一化处理
3. 输出格式包含线路信息、日期、预测结果和修复结果
4. 优化训练过程，减少不必要的输出
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
from datetime import datetime
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class PIRConfig:
    """PIR模型配置类 - 简化版"""

    def __init__(self):
        # 基本配置
        self.seq_len = 32
        self.pred_len = 1
        self.enc_in = 4
        self.d_model = 128  # 增加模型复杂度以更好拟合1-wMAPE
        self.n_heads = 4  # 减少注意力头数
        self.dropout = 0.2  # 增加Dropout防止过拟合

        # PIR配置
        self.refine_d_model = 64  # 增加以提升性能
        self.refine_d_ff = 256  # 增加以提升性能
        self.refine_layers = 2  # 增加层数
        self.retrieval_num = 10  # 增加检索数量以获取更多相似样本。k值
        self.use_norm = True

        # 训练配置
        self.batch_size = 64
        self.learning_rate = 0.00005  # 进一步降低学习率，避免过快收敛
        self.epochs = 300  # 增加训练轮数，给模型更多学习时间
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 特征归一化配置 - 使用standard避免负数结果问题
        self.normalization_method = 'standard'  # 'standard' 或 'minmax'

        # 路径配置
        self.data_dir = os.path.join('preprocessing', 'data')
        self.results_dir = os.path.join('preprocessing', 'results')


class FeatureNormalizer:
    """特征归一化处理器"""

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
    """质量估计器 - 与PIR.py保持一致"""

    def __init__(self, config):
        super(QualityEstimator, self).__init__()

        self.seq_proj = nn.Linear(config.seq_len, config.refine_d_model)
        self.pred_proj = nn.Linear(config.pred_len, config.refine_d_model)
        self.activation = nn.Sigmoid()

        # 损失估计网络 - 与原始PIR保持一致
        self.loss_estimation = nn.Sequential(
            nn.Linear(3 * config.refine_d_model, config.refine_d_model),
            nn.GELU(),
            nn.Linear(config.refine_d_model, 1),
            nn.ReLU()
        )

        # 质量估计 - 与原始PIR保持一致
        self.quality_estimation = nn.Sequential(
            nn.Linear(1, 1),
            self.activation
        )

        # 检索权重网络 - 与原始PIR保持一致
        self.retrieval_weight = nn.Sequential(
            nn.Linear(config.retrieval_num + 1, config.refine_d_model),
            nn.GELU(),
            nn.Linear(config.refine_d_model, 1),
            self.activation
        )

        # 初始化质量估计层的权重 - 与原始PIR保持一致
        self.quality_estimation[0].weight = nn.Parameter(torch.ones(1, 1))
        self.quality_estimation[0].bias = nn.Parameter(torch.zeros(1, ))

    def forward(self, x_enc, x_pred, sims, channel_indicator):
        """前向传播 - 与原始PIR保持一致"""
        # 投影
        x_enc_proj = self.seq_proj(x_enc.permute(0, 2, 1))  # [bs, enc_in, d_model]
        x_pred_proj = self.pred_proj(x_pred.permute(0, 2, 1))  # [bs, enc_in, d_model]

        # 损失估计 - 拼接三个特征：输入序列、预测结果、通道指示器
        loss_estimated = self.loss_estimation(torch.cat([x_enc_proj, x_pred_proj, channel_indicator], dim=-1))

        # 质量评估 - 将估计的损失转换为质量分数
        alpha = self.quality_estimation(loss_estimated).permute(0, 2, 1)  # [bs, 1, enc_in]

        # 检索权重计算 - 结合损失估计和相似度
        beta = self.retrieval_weight(torch.cat([loss_estimated, sims], dim=-1)).permute(0, 2, 1)  # [bs, 1, enc_in]

        return loss_estimated, alpha, beta


class PIRRefiner(nn.Module):
    """PIR修正器 - 简化版"""

    def __init__(self, config):
        super(PIRRefiner, self).__init__()

        self.embedding = nn.Linear(config.pred_len, config.refine_d_model)

        # 简化的Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.refine_d_model,#模型维度，token的向量表示维度
            nhead=config.n_heads,
            dim_feedforward=config.refine_d_ff,#前馈网络维度，通常是d_model的4倍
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
    """PIR优化模型 - 主模型"""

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

        # 通道指示器 - 与原始PIR保持一致
        self.channel_indicator = nn.Parameter(
            torch.randn(config.enc_in, config.refine_d_model) + torch.ones(config.enc_in, config.refine_d_model)
        )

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
        k = min(self.config.retrieval_num, self.keys.shape[0])  # 确保k不超过可用的键数量

        if self.keys.shape[0] == 0:
            # 如果没有键，返回零张量
            retrieval_results = torch.zeros_like(x_enc[:, :self.config.pred_len, :])
            sims = torch.zeros(bs, self.config.enc_in, k, device=x_enc.device)
            return retrieval_results, sims

        # 计算相似度
        similarities = self.cosine_similarity(x_enc, self.keys)  # [enc_in, bs, num_keys]

        # 获取top-k，确保k不超过可用数量
        actual_k = min(k, similarities.shape[2])
        dis_topk, indices_topk = torch.topk(similarities, dim=2, k=actual_k)
        sims = dis_topk.permute(1, 0, 2)  # [bs, enc_in, actual_k]

        probs_topk = torch.softmax(dis_topk, dim=2).unsqueeze(-1)  # [enc_in, bs, actual_k, 1]

        # 获取对应的值，修复维度问题
        # self.values: [num_keys, pred_len, enc_in]
        values_permuted = self.values.permute(2, 0, 1)  # [enc_in, num_keys, pred_len]
        values_expanded = values_permuted.unsqueeze(1).expand(-1, bs, -1, -1)  # [enc_in, bs, num_keys, pred_len]

        # 扩展索引以匹配pred_len维度
        indices_expanded = indices_topk.unsqueeze(-1).expand(-1, -1, -1, self.config.pred_len)

        # 收集对应的值
        gathered_values = torch.gather(values_expanded, 2, indices_expanded)  # [enc_in, bs, actual_k, pred_len]

        # 加权平均
        retrieval_results = torch.sum(probs_topk * gathered_values, dim=2)  # [enc_in, bs, pred_len]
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
        bs = x_enc.shape[0]
        channel_indicator_expanded = self.channel_indicator.unsqueeze(0).repeat(bs, 1, 1)
        loss_estimated, alpha, beta = self.quality_estimator(x_enc, x_pred, sims, channel_indicator_expanded)

        # 4. 自适应融合
        alpha_expanded = alpha.expand(-1, x_pred.shape[1], -1)
        beta_expanded = beta.expand(-1, x_pred.shape[1], -1)

        enhanced_pred = x_pred + alpha_expanded * refine_out + beta_expanded * retrieval_results

        return enhanced_pred, (x_pred, loss_estimated)


class PIRDataset(Dataset):
    """PIR数据集 - 简化版"""

    def __init__(self, input_sequences, initial_predictions, true_targets, metadata=None):
        self.input_sequences = torch.FloatTensor(input_sequences)
        self.initial_predictions = torch.FloatTensor(initial_predictions)
        self.true_targets = torch.FloatTensor(true_targets)
        self.metadata = metadata  # 包含线路信息和日期

    def __len__(self):
        return len(self.input_sequences)

    def __getitem__(self, idx):
        return {
            'x_enc': self.input_sequences[idx],
            'x_pred': self.initial_predictions[idx],
            'y_true': self.true_targets[idx],
            'index': idx,
            'metadata': self.metadata[idx] if self.metadata is not None else None
        }




class PIROptimizedTrainer:
    """PIR优化训练器"""

    def __init__(self, config):
        self.config = config
        self.device = torch.device(config.device)
        self.model = PIROptimizedModel(config).to(self.device)

        # 优化器 - 改用Adam并增加权重衰减防止过拟合
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=1e-4,  # 增加权重衰减
            betas=(0.9, 0.999),
            eps=1e-8
        )
        self.criterion = nn.L1Loss()  # 改用MAE损失，更适合1-wMAPE优化

        # 添加学习率调度器 - 更保守的调度策略
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=8, verbose=True, min_lr=1e-7
        )

        # 早停参数 - 更宽松的早停策略
        self.patience = 20
        self.best_loss = float('inf')
        self.patience_counter = 0

        # 创建目录
        os.makedirs(config.results_dir, exist_ok=True)

        print(f"PIR优化模型初始化完成 - 设备: {self.device}")

    def load_data(self):
        """加载数据"""
        print("加载PIR数据...")

        # 检查监督学习数据
        input_file = os.path.join(self.config.results_dir, 'pir_input_sequences_supervised.npy')
        initial_file = os.path.join(self.config.results_dir, 'pir_initial_predictions_supervised.npy')
        target_file = os.path.join(self.config.results_dir, 'pir_true_targets_supervised.npy')
        mapping_file = os.path.join(self.config.results_dir, 'pir_mapping_supervised.csv')

        if not all(os.path.exists(f) for f in [input_file, initial_file, target_file]):
            print("监督学习数据不存在，正在生成...")
            self._generate_supervised_data()

        # 加载数据
        input_sequences = np.load(input_file)
        initial_predictions = np.load(initial_file)
        true_targets = np.load(target_file)

        # 加载元数据
        metadata = None
        if os.path.exists(mapping_file):
            mapping_df = pd.read_csv(mapping_file)
            metadata = mapping_df.to_dict('records')

        print(f"数据加载完成: {len(input_sequences)} 样本")

        # 特征归一化
        print("应用特征归一化...")
        self.model.normalizer.fit(input_sequences)

        input_sequences_norm = self.model.normalizer.transform(input_sequences)
        initial_predictions_norm = self.model.normalizer.transform(initial_predictions)
        true_targets_norm = self.model.normalizer.transform(true_targets)

        # 创建数据集
        dataset = PIRDataset(input_sequences_norm, initial_predictions_norm, true_targets_norm, metadata)

        # 分割数据 - 80%训练 20%验证
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

        self.train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True)
        self.val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False)

        # 构建检索索引
        self.model.construct_index(train_size)

        print(f"训练集: {train_size}, 验证集: {val_size}")

        return metadata

    def _generate_supervised_data(self):
        """生成监督学习数据"""
        try:
            from preprocessing.data_preprocessor_fixed import preprocess_data_for_supervised_learning
            result = preprocess_data_for_supervised_learning()
            if not result or not result.get('success', False):
                raise RuntimeError("数据预处理失败")
        except ImportError:
            raise FileNotFoundError("请先运行 preprocessing/data_preprocessor_fixed.py 生成数据")

    def build_retrieval_database(self):
        """构建检索数据库"""
        print("构建检索数据库...")

        self.model.eval()
        with torch.no_grad():
            for batch in self.train_loader:
                x_enc = batch['x_enc'].to(self.device)
                y_true = batch['y_true'].to(self.device)
                indices = batch['index']

                self.model.add_key_value(x_enc, y_true, indices)

        print("检索数据库构建完成")

    def evaluate_validation(self):
        """评估验证集性能"""
        self.model.eval()
        total_val_loss = 0

        with torch.no_grad():
            for batch in self.val_loader:
                x_enc = batch['x_enc'].to(self.device)
                x_pred = batch['x_pred'].to(self.device)
                y_true = batch['y_true'].to(self.device)

                enhanced_pred, (original_pred, loss_estimated) = self.model(x_enc, x_pred, mode='inference')
                val_loss = self.criterion(enhanced_pred, y_true)
                total_val_loss += val_loss.item()

        avg_val_loss = total_val_loss / len(self.val_loader)
        return avg_val_loss

    def train(self):
        """训练模型"""
        print("开始训练...")

        best_val_loss = float('inf')

        for epoch in range(self.config.epochs):
            # 训练阶段
            self.model.train()
            total_train_loss = 0

            for batch in self.train_loader:
                x_enc = batch['x_enc'].to(self.device)
                x_pred = batch['x_pred'].to(self.device)
                y_true = batch['y_true'].to(self.device)

                self.optimizer.zero_grad()

                enhanced_pred, (original_pred, loss_estimated) = self.model(x_enc, x_pred, mode='inference')
                loss = self.criterion(enhanced_pred, y_true)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(self.train_loader)

            # 验证阶段
            avg_val_loss = self.evaluate_validation()

            print(
                f"Epoch {epoch + 1}/{self.config.epochs}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")

            # 学习率调度 - 基于验证集损失
            self.scheduler.step(avg_val_loss)

            # 早停机制 - 基于验证集损失
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.patience_counter = 0
                self._save_model(epoch, avg_val_loss)
                print(f"  -> 新的最佳验证损失: {avg_val_loss:.6f}")
            else:
                self.patience_counter += 1
                print(f"  -> 验证集无改进，patience: {self.patience_counter}/{self.patience}")

            # 检查早停
            if self.patience_counter >= self.patience:
                print(f"早停触发！连续{self.patience}轮验证集无改进")
                break

        print("训练完成")
        return best_val_loss

    def evaluate_and_save_results(self, metadata=None):
        """评估模型并保存结果 - 使用验证集"""
        print("评估模型...")

        self.model.eval()
        all_enhanced_preds = []
        all_original_preds = []
        all_true_targets = []
        all_loss_estimated = []  # 新增：保存loss_estimated
        all_indices = []
        all_metadata = []

        with torch.no_grad():
            for batch in self.val_loader:
                x_enc = batch['x_enc'].to(self.device)
                x_pred = batch['x_pred'].to(self.device)
                y_true = batch['y_true'].to(self.device)

                enhanced_pred, (original_pred, loss_estimated) = self.model(x_enc, x_pred, mode='inference')

                # 反归一化
                enhanced_pred_denorm = self.model.normalizer.inverse_transform(enhanced_pred.cpu().numpy())
                x_pred_denorm = self.model.normalizer.inverse_transform(x_pred.cpu().numpy())
                y_true_denorm = self.model.normalizer.inverse_transform(y_true.cpu().numpy())

                all_enhanced_preds.append(enhanced_pred_denorm)
                all_original_preds.append(x_pred_denorm)
                all_true_targets.append(y_true_denorm)
                all_loss_estimated.append(loss_estimated.cpu().numpy())  # 新增：保存loss_estimated
                all_indices.extend(batch['index'].tolist())

                # 收集元数据
                if batch['metadata'] is not None:
                    all_metadata.extend([m for m in batch['metadata'] if m is not None])

        # 合并结果
        enhanced_preds = np.concatenate(all_enhanced_preds, axis=0)
        original_preds = np.concatenate(all_original_preds, axis=0)
        true_targets = np.concatenate(all_true_targets, axis=0)
        loss_estimated_all = np.concatenate(all_loss_estimated, axis=0)  # 新增：合并loss_estimated

        # 保存结果
        return self._save_detailed_results(enhanced_preds, original_preds, true_targets, loss_estimated_all, all_indices, all_metadata)

    def _save_detailed_results(self, enhanced_preds, original_preds, true_targets, loss_estimated, indices, metadata):
        """保存详细结果，包含线路信息和日期"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 创建结果数据
        results_data = []

        for i in range(len(enhanced_preds)):
            # 获取预测值（假设只有一个特征用于预测）
            enhanced_val = enhanced_preds[i].flatten()[0] if enhanced_preds[i].size > 1 else enhanced_preds[i].item()
            original_val = original_preds[i].flatten()[0] if original_preds[i].size > 1 else original_preds[i].item()
            true_val = true_targets[i].flatten()[0] if true_targets[i].size > 1 else true_targets[i].item()

            # 计算改进指标
            improvement = enhanced_val - original_val
            improvement_pct = (improvement / original_val * 100) if original_val != 0 else 0

            # 基础结果数据
            result_row = {
                'sample_index': i,
                'original_prediction': original_val,
                'enhanced_prediction': enhanced_val,
                'true_value': true_val,
                'loss_estimated': float(loss_estimated[i]) if i < len(loss_estimated) else 0.0,  # 新增：loss_estimated
                'improvement': improvement,
                'improvement_percentage': improvement_pct,
                'original_error': abs(original_val - true_val),
                'enhanced_error': abs(enhanced_val - true_val)
            }

            # 添加线路信息和日期（如果有元数据）
            if i < len(metadata) and metadata[i] is not None:
                meta = metadata[i]
                # 检查meta是否为字典类型，如果不是则跳过
                if isinstance(meta, dict):
                    result_row.update({
                        'line_code': meta.get('line_code', ''),
                        'dt': meta.get('dt', ''),
                        'predict_date': meta.get('predict_date', ''),
                        'composite_key': meta.get('composite_key', '')
                    })
                else:
                    # 如果meta不是字典，则使用默认值
                    result_row.update({
                        'line_code': '',
                        'dt': '',
                        'predict_date': '',
                        'composite_key': str(meta) if meta is not None else ''
                    })
            else:
                result_row.update({
                    'line_code': '',
                    'dt': '',
                    'predict_date': '',
                    'composite_key': ''
                })

            results_data.append(result_row)

        # 保存CSV文件
        results_df = pd.DataFrame(results_data)
        results_file = os.path.join(self.config.results_dir, f'pir_optimized_results_{timestamp}.csv')
        results_df.to_csv(results_file, index=False, encoding='utf-8')

        # 保存loss_estimated的numpy文件
        loss_estimated_file = os.path.join(self.config.results_dir, f'pir_loss_estimated_{timestamp}.npy')
        np.save(loss_estimated_file, loss_estimated)
        
        # 保存alpha和beta权重
        alpha_beta_file = os.path.join(self.config.results_dir, f'pir_alpha_beta_{timestamp}.npy')
        # 这里需要获取alpha和beta值，由于它们是在模型内部计算的，我们需要重新运行一次前向传播来获取
        # 为了简化，我们暂时不保存alpha和beta，或者可以在后续版本中实现

        # 计算总体统计
        total_samples = len(results_data)
        improved_samples = sum(1 for r in results_data if r['improvement_percentage'] > 0)
        avg_improvement = np.mean([r['improvement_percentage'] for r in results_data])
        
        # 计算loss_estimated的统计
        avg_loss_estimated = np.mean([r['loss_estimated'] for r in results_data])

        print(f"结果已保存到: {results_file}")
        print(f"loss_estimated已保存到: {loss_estimated_file}")
        print(f"总样本数: {total_samples}")
        print(f"改进样本数: {improved_samples} ({improved_samples / total_samples * 100:.1f}%)")
        print(f"平均改进百分比: {avg_improvement:.2f}%")
        print(f"平均损失估计: {avg_loss_estimated:.4f}")

        return {
            'results_file': results_file,
            'loss_estimated_file': loss_estimated_file,
            'total_samples': total_samples,
            'improved_samples': improved_samples,
            'avg_improvement': avg_improvement,
            'avg_loss_estimated': avg_loss_estimated
        }

    def _save_model(self, epoch, loss):
        """保存模型"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(self.config.results_dir, f'pir_optimized_model_{timestamp}.pth')

        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.config,
            'normalizer': self.model.normalizer
        }, model_path)


def main():
    """主函数"""
    print("=== PIR优化模型训练 ===")

    # 创建配置
    config = PIRConfig()

    # 创建训练器
    trainer = PIROptimizedTrainer(config)

    try:
        # 1. 加载数据
        metadata = trainer.load_data()

        # 2. 构建检索数据库
        trainer.build_retrieval_database()

        # 3. 训练模型
        best_loss = trainer.train()

        # 4. 评估并保存结果
        results = trainer.evaluate_and_save_results(metadata)

        print("\n=== 训练完成 ===")
        print(f"最佳损失: {best_loss:.6f}")
        print(f"结果文件: {results['results_file']}")
        print("PIR优化模型训练成功完成！")

    except Exception as e:
        print(f"训练失败: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()