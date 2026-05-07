#!/usr/bin/env python3
"""
时间序列数据处理器
用于处理物流线路时间序列数据，包含异常检测、数据清洗和特征工程
输出形状: [通道, 序列长度, 特征]
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings

from sklearn.preprocessing import StandardScaler, MinMaxScaler

warnings.filterwarnings('ignore')


class TimeSeriesProcessor:
    """时间序列数据处理器"""

    def __init__(self,
                 seq_length: int = 96,
                 pred_length: int = 1,
                 feature_cols: List[str] = None,
                 target_col: str = 'volume_detail',
                 time_col: str = 'line_date',
                 channel_col: str = 'line_code'):
        """
        初始化处理器
        
        Args:
            hist_length: 历史序列长度
            pred_length: 预测序列长度
            feature_cols: 特征列列表
            target_col: 目标列
            time_col: 时间列
            channel_col: 通道列
        """
        self.seq_length = seq_length
        self.pred_length = pred_length
        self.total_length = seq_length + pred_length
        self.target_col = target_col
        self.time_col = time_col
        self.channel_col = channel_col

        # 默认特征列
        if feature_cols is None:
            self.feature_cols = ['volume_detail', 'linked_volume_detail', 'forecast_value']
        else:
            self.feature_cols = feature_cols

        # 初始化处理器
        self.scalers = {}
        self.channel_stats = {}
        self.data_quality_stats = {}

    def load_data(self, file_path: str) -> pd.DataFrame:
        """加载数据"""
        try:
            usecols = ['line_date', 'line_code', 'depart_time', 'line_type', 'business_type',
                       'start_node_code', 'end_node_code',
                       'volume_detail', 'linked_volume_detail', 'forecast_value']
            df = pd.read_csv(file_path, usecols=usecols)
            print(f"原始数据形状: {df.shape}")
            print("数据类型:\n", df[self.feature_cols].dtypes)
            return df
        except Exception as e:
            print(f"数据加载失败: {e}")
            raise

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        异常检测
        返回异常检测结果和清洗后的数据
        """
        anomalies = {}
        cleaned_df = df.copy()

        # 1. 缺失值检测
        missing_stats = {}
        for col in self.feature_cols:
            if col in df.columns:
                missing_count = df[col].isna().sum()
                missing_pct = missing_count / len(df) * 100
                missing_stats[col] = {
                    'count': missing_count,
                    'percentage': missing_pct
                }

        self.data_quality_stats['missing_values'] = missing_stats

        # 2. 异常值检测（使用IQR方法）
        outlier_stats = {}
        for col in self.feature_cols:
            if col in df.columns:
                # 计算IQR
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR

                # 检测异常值
                outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
                outlier_count = outliers.sum()
                outlier_pct = outlier_count / len(df) * 100

                outlier_stats[col] = {
                    'count': outlier_count,
                    'percentage': outlier_pct,
                    'bounds': (lower_bound, upper_bound)
                }

                # 标记异常值
                cleaned_df[f'{col}_is_outlier'] = outliers

        self.data_quality_stats['outliers'] = outlier_stats

        # 3. 时间序列异常检测
        # time_anomalies = self._detect_time_series_anomalies(df)
        # self.data_quality_stats['time_anomalies'] = time_anomalies

        return cleaned_df

    def _detect_time_series_anomalies(self, df: pd.DataFrame) -> Dict:
        """时间序列异常检测"""
        time_stats = {}

        # 按通道分组检测
        for channel in df[self.channel_col].unique():
            channel_data = df[df[self.channel_col] == channel].copy()
            channel_data[self.time_col] = pd.to_datetime(channel_data[self.time_col])
            channel_data = channel_data.sort_values(self.time_col)

            # 检测时间间隔异常
            time_diffs = channel_data[self.time_col].diff().dt.days
            irregular_intervals = (time_diffs != 1) & (time_diffs.notna())

            # 检测数值突变
            if self.target_col in channel_data.columns:
                target_diff = channel_data[self.target_col].diff()
                target_changes = np.abs(target_diff) > target_diff.std() * 3

                time_stats[channel] = {
                    'irregular_intervals': irregular_intervals.sum(),
                    'target_sudden_changes': target_changes.sum(),
                    'total_records': len(channel_data)
                }

        return time_stats

    def clean_train_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        全局数据清洗，在训练全集上做的操作
        处理缺失值、异常值和时间序列问题
        PS:训练集要修正，测试集要剔除
        """
        cleaned_df = df.copy()

        # 1. 处理缺失值
        original_count = len(cleaned_df)
        print(f"处理目标值为空...")
        print(f"删除前的行数: {original_count}")
        cleaned_df = cleaned_df.dropna(subset=[self.target_col])
        # 删除后记录数据量
        final_count = len(cleaned_df)
        print(f"删除了 {original_count - final_count} 行")


        # 使用通道内中位数填充
        cleaned_df['forecast_value'] = cleaned_df.groupby(self.channel_col)['forecast_value'].transform(
            lambda x: x.fillna(x.median())
        )
        # 通道内全为空则用整体均值填充
        cleaned_df['forecast_value'] = cleaned_df['forecast_value'].fillna(cleaned_df['forecast_value'].mean())
        # linked_volume_detail没有缺失值，不用处理

        # 3. 处理负值（体积不能为负）
        for col in self.feature_cols:
            if col in cleaned_df.columns:
                cleaned_df[col] = cleaned_df[col].clip(lower=0)

        # 2. 处理异常值
        for col in self.feature_cols:
            if (col in cleaned_df.columns
                    and col != self.target_col
                    and f'{col}_is_outlier' in cleaned_df.columns):
                # 用通道内中位数替换异常值，target的异常值不会被处理
                mask = cleaned_df[f'{col}_is_outlier']
                channel_medians = cleaned_df.groupby(self.channel_col)[col].transform('median')
                cleaned_df.loc[mask, col] = channel_medians[mask]

        # 4. 转换时间
        cleaned_df[self.time_col] = pd.to_datetime(cleaned_df[self.time_col])

        # 5. 新增od特征列
        cleaned_df['od'] = cleaned_df['start_node_code'].astype(str) + '|' + cleaned_df['end_node_code'].astype(str)

        return cleaned_df

    def feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        特征工程
        创建时间特征和统计特征
        """
        feature_df = df.copy()

        select_feat = ['line_date', 'line_code'] + self.feature_cols + ['month', 'day', 'dayofweek', 'quarter', 'is_weekend'] + ['od_hash', 'depart_time', 'line_type']

        # 1. 时间特征
        # feature_df['year'] = feature_df[self.time_col].dt.year
        feature_df['month'] = feature_df[self.time_col].dt.month / 12 - 0.5
        feature_df['day'] = feature_df[self.time_col].dt.day / 31 - 0.5
        feature_df['dayofweek'] = feature_df[self.time_col].dt.dayofweek / 6 - 0.5
        feature_df['quarter'] = feature_df[self.time_col].dt.quarter / 4 - 0.5
        feature_df['is_weekend'] = feature_df['dayofweek'].isin([5, 6]).astype(int) - 0.5

        # 5. 业务特征
        # 短途传站只有10,11
        feature_df.loc[feature_df['line_type'] == 10, 'line_type'] = -0.5
        feature_df.loc[feature_df['line_type'] == 11, 'line_type'] = 0.5

        # 6. od特征使用hash数值化
        feature_df['od_hash'] = feature_df['od'].apply(lambda x: hash(x) % 15000)

        # 7. 新增depart_time数值化特征，depart_time是12:35:00形式的字符串，每半小时1个值，共48个值
        feature_df['depart_time'] = feature_df['depart_time'].apply(lambda x: int(x.split(':')[0]) * 2 + int(x.split(':')[1]) // 30) / 48

        return feature_df[select_feat]

    def normalize_features(self, df: pd.DataFrame, fit_scalers: bool = True) -> pd.DataFrame:
        """特征标准化"""
        normalized_df = df.copy()

        # 数值特征列
        numeric_cols = ['volume_detail', 'linked_volume_detail', 'forecast_value'] + \
                       [col for col in df.columns if
                        col.endswith(('_lag_', '_ma_', '_std_', '_max_', '_min_', '_ratio'))]

        for col in numeric_cols:
            if col in df.columns:
                if fit_scalers:
                    # 为每个通道单独拟合标准化器
                    self.scalers[col] = {}
                    for channel in df[self.channel_col].unique():
                        channel_data = df[df[self.channel_col] == channel][col].dropna()
                        if len(channel_data) > 0:
                            scaler = StandardScaler()
                            scaler.fit(channel_data.values.reshape(-1, 1))
                            self.scalers[col][channel] = scaler

                # 应用标准化
                if col in self.scalers:
                    normalized_df[col] = df.groupby(self.channel_col)[col].transform(
                        lambda x: self._apply_channel_scaler(x, col, x.name[0] if hasattr(x, 'name') else None)
                    )

        return normalized_df

    def _apply_channel_scaler(self, series, col_name, channel):
        """应用通道特定的标准化器"""
        if channel in self.scalers.get(col_name, {}):
            scaler = self.scalers[col_name][channel]
            normalized = scaler.transform(series.values.reshape(-1, 1)).flatten()
            return pd.Series(normalized, index=series.index)
        return series

    def supplementation_past_group(self, group: pd.DataFrame, past_date_range: pd.DatetimeIndex) -> pd.DataFrame:
        """填充时间序列以满足模型输入"""
        other_cols = [col for col in group.columns if col not in self.feature_cols and col not in ['line_date']]

        # 确定序列数据的起始与终止点
        complete_df = pd.DataFrame({
            'line_date': past_date_range,
        })
        group_supple = pd.merge(complete_df, group, on=['line_date'], how='left')

        # 其他数据用历史数据填充
        group_supple[other_cols] = group_supple[other_cols].fillna(method='ffill').fillna(method='bfill')
        # 3个数字序列特征在无发运下，是简单填0，后续可以考虑把上游和场地预报补充上真值
        # 没连接上数和无发运的都是0，也合理
        group_supple[self.feature_cols] = group_supple[self.feature_cols].fillna(0)

        # column_name = 'line_code'
        # has_nulls = group_supple[column_name].isnull().any()
        # if has_nulls:
        #     null_count = group_supple[column_name].isnull().sum()
        #     print(f"列 '{column_name}' 有空值: {null_count} 个")

        return group_supple

    def create_sequences(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        创建时间序列序列
        输出形状: [通道, 序列长度, 特征]
        """
        sequences = []
        targets = []

        df[self.time_col] = pd.to_datetime(df[self.time_col])

        print(f"原通道数量: {len(df[self.channel_col].unique())}")
        df = df.groupby(self.channel_col).filter(lambda x: len(x) >= self.total_length)
        print(f"删除数据长度不足的通道后: {len(df[self.channel_col].unique())}")

        for channel in df[self.channel_col].unique():
            channel_data = df[df[self.channel_col] == channel].copy()
            channel_data = channel_data.sort_values(self.time_col)

            # 检查数据长度
            # if len(channel_data) < self.total_length:
            #     print(f"通道 {channel} 数据长度不足: {len(channel_data)} < {self.total_length}")
            #     continue

            # 创建序列
            channel_sequences = []
            channel_targets = []

            # 实际仅支持pred_length=1。如果pred_length>1，还需要考虑目标序列的时间连续性
            for i in range(len(channel_data) - self.pred_length, self.seq_length - 1, -1):
                # 相对于某个目标时间，如果特征太稀疏，则跳过。必须包含等于，防止刚好补充的全是空值
                hist_day_diff = channel_data.iloc[i][self.time_col] - channel_data.iloc[i - self.seq_length][self.time_col]
                future_day_diff = channel_data.iloc[i + self.pred_length - 1][self.time_col] - channel_data.iloc[i][self.time_col]
                if  hist_day_diff >= pd.Timedelta(days=self.seq_length * 2):
                    print(f"通道 {channel} 的目标样本 {channel_data.iloc[i][self.time_col]} 特征稀疏: {hist_day_diff.days} >= {self.seq_length * 2}")
                    continue

                if hist_day_diff == pd.Timedelta(days=self.seq_length) and future_day_diff == pd.Timedelta(days=self.pred_length - 1):
                    # 直接提取序列
                    sequence = channel_data.iloc[i - self.seq_length:i]
                    target = channel_data.iloc[i:i + self.pred_length]
                else:
                    # 先填补时间序列
                    start_period = channel_data.iloc[i][self.time_col] - pd.Timedelta(days=self.seq_length)
                    end_period = channel_data.iloc[i][self.time_col] + pd.Timedelta(days=self.pred_length - 1)
                    past_date_range = pd.date_range(start=start_period,
                                                    end=end_period,
                                                    freq='D')
                    supplementation_df = self.supplementation_past_group(channel_data, past_date_range)
                    sequence = supplementation_df.iloc[:self.seq_length]
                    target = supplementation_df.iloc[self.seq_length:self.seq_length + self.pred_length]

                channel_sequences.append(sequence)
                channel_targets.append(target)

            if channel_sequences:
                sequences.extend(channel_sequences)
                targets.extend(channel_targets)
                # channel_names.extend([channel] * len(channel_sequences))

        merged_sequence_df = pd.concat(sequences, ignore_index=True)
        X = self.feature_engineering(merged_sequence_df)
        merged_target_df = pd.concat(targets, ignore_index=True)
        y = self.feature_engineering(merged_target_df)

        # 转换为numpy数组
        # X = np.array(sequences)  # [样本数, 序列长度, 特征数]
        # y = np.array(targets)  # [样本数, 预测长度]

        print(f"序列数据形状: X={X.shape}, y={y.shape}")
        print(f"通道数量: {len(df[self.channel_col].unique())}")
        print(f"有效序列数量: {len(merged_target_df[self.channel_col].unique())}")

        return X, y


    def create_sequences_pad_first(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        创建时间序列序列
        输出形状: [通道, 序列长度, 特征]
        """
        sequences = []
        targets = []

        df[self.time_col] = pd.to_datetime(df[self.time_col])

        print(f"原通道数量: {len(df[self.channel_col].unique())}")
        df = df.groupby(self.channel_col).filter(lambda x: len(x) >= self.total_length)
        print(f"删除数据长度不足的通道后: {len(df[self.channel_col].unique())}")

        for channel in df[self.channel_col].unique():
            channel_data = df[df[self.channel_col] == channel].copy()
            channel_data = channel_data.sort_values(self.time_col)

            # 创建序列
            channel_sequences = []
            channel_targets = []

            # pad
            start_period = channel_data.iloc[0][self.time_col]
            end_period = channel_data.iloc[-1][self.time_col]
            past_date_range = pd.date_range(start=start_period,
                                            end=end_period,
                                            freq='D')
            supplementation_df = self.supplementation_past_group(channel_data, past_date_range)

            for i in range(len(supplementation_df) - self.pred_length, self.seq_length - 1, -1):
                # 直接提取序列
                sequence = supplementation_df.iloc[i - self.seq_length:i]
                target = supplementation_df.iloc[i:i + self.pred_length]
                
                # 如果要预测的时序数据之和小于1，则跳过这个样本
                target_sum = target[self.target_col].sum()
                if target_sum < 1:
                    print(f"通道 {channel} 的目标样本 {supplementation_df.iloc[i][self.time_col]} 预测值之和小于1: {target_sum}，跳过该样本")
                    continue

                channel_sequences.append(sequence)
                channel_targets.append(target)

            if channel_sequences:
                sequences.extend(channel_sequences)
                targets.extend(channel_targets)
                # channel_names.extend([channel] * len(channel_sequences))

        merged_sequence_df = pd.concat(sequences, ignore_index=True)
        X = self.feature_engineering(merged_sequence_df)
        merged_target_df = pd.concat(targets, ignore_index=True)
        y = self.feature_engineering(merged_target_df)

        print(f"序列数据形状: X={X.shape}, y={y.shape}")
        print(f"通道数量: {len(df[self.channel_col].unique())}")
        print(f"有效序列数量: {len(merged_target_df[self.channel_col].unique())}")

        return X, y


    def create_dense_sequences(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        创建时间序列序列
        输出形状: [通道, 序列长度, 特征]
        """
        sequences = []
        targets = []

        df[self.time_col] = pd.to_datetime(df[self.time_col])

        print(f"原通道数量: {len(df[self.channel_col].unique())}")
        df = df.groupby(self.channel_col).filter(lambda x: len(x) >= self.total_length)
        print(f"删除数据长度不足的通道后: {len(df[self.channel_col].unique())}")

        for channel in df[self.channel_col].unique():
            channel_data = df[df[self.channel_col] == channel].copy()
            channel_data = channel_data.sort_values(self.time_col)

            # 创建序列
            channel_sequences = []
            channel_targets = []

            # 实际仅支持pred_length=1。如果pred_length>1，还需要考虑目标序列的时间连续性
            for i in range(len(channel_data) - self.pred_length, self.seq_length - 1, -1):
                # 相对于某个目标时间，如果特征太稀疏，则跳过。必须包含等于，防止刚好补充的全是空值
                day_diff = channel_data.iloc[i][self.time_col] - channel_data.iloc[i - self.seq_length][self.time_col]
                future_day_diff = channel_data.iloc[i + self.pred_length - 1][self.time_col] - channel_data.iloc[i][self.time_col]

                if day_diff == pd.Timedelta(days=self.seq_length) and future_day_diff == pd.Timedelta(days=self.pred_length - 1):
                    # 直接提取序列
                    sequence = channel_data.iloc[i - self.seq_length:i]
                    target = channel_data.iloc[i:i + self.pred_length]

                    channel_sequences.append(sequence)
                    channel_targets.append(target)

            if channel_sequences:
                sequences.extend(channel_sequences)
                targets.extend(channel_targets)
                # channel_names.extend([channel] * len(channel_sequences))

        merged_sequence_df = pd.concat(sequences, ignore_index=True)
        X = self.feature_engineering(merged_sequence_df)
        merged_target_df = pd.concat(targets, ignore_index=True)
        y = self.feature_engineering(merged_target_df)

        print(f"序列数据形状: X={X.shape}, y={y.shape}")
        print(f"通道数量: {len(df[self.channel_col].unique())}")
        print(f"有效序列数量: {len(merged_target_df[self.channel_col].unique())}")

        return X, y

    def process_pipeline(self, file_path: str, save_path: Optional[str] = None) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """
        完整的数据处理流程
        """
        print("=== 开始时间序列数据处理 ===")

        # 1. 加载数据
        print("1. 加载数据...")
        df = self.load_data(file_path)

        # 2. 异常检测
        print("2. 异常检测...")
        cleaned_df = self.detect_anomalies(df)

        # 3. 数据清洗
        print("3. 全局数据清洗...")
        cleaned_df = self.clean_train_data(cleaned_df)

        # 4. 特征工程
        print("4. 特征工程...")
        # feature_df = self.feature_engineering(cleaned_df)

        # 5. 特征标准化
        print("5. 特征标准化...")
        # normalized_df = self.normalize_features(feature_df)

        # 6. 创建序列
        print("6. 创建序列...")
        # X, y = self.create_sequences(cleaned_df)
        X, y = self.create_dense_sequences(cleaned_df)
        # X, y = self.create_sequences_pad_first(cleaned_df)

        # 7. 数据质量报告
        quality_report = {
            'original_shape': df.shape,
            'cleaned_shape': cleaned_df.shape,
            # 'feature_shape': feature_df.shape,
            'sequence_shape': X.shape,
            'target_shape': y.shape,
            'data_quality_stats': self.data_quality_stats,
            # 'channel_names': list(set(channel_names)),
            'total_sequences': len(X)
        }

        print("=== 数据处理完成 ===")
        print(f"最终输出形状: X={X.shape}, y={y.shape}")

        print("\n最终空值统计:")
        print(X.isnull().sum())
        print(y.isnull().sum())

        # 保存处理结果
        if save_path:
            print(f"开始保存数据......")
            # np.savez(save_path, X=X, y=y)
            X.to_parquet(f'{save_path}_X.parquet', engine='pyarrow', compression='snappy')
            y.to_parquet(f'{save_path}_y.parquet', engine='pyarrow', compression='snappy')
            # y.to_csv(f'{save_path}_y.csv')
            print(f"数据已保存到: {save_path}")

        return X, y, quality_report


# 使用示例
if __name__ == "__main__":
    # 初始化处理器
    processor = TimeSeriesProcessor(
        seq_length=14,
        pred_length=2,
        feature_cols=['volume_detail']
    )

    # 处理数据
    X, y, report = processor.process_pipeline(
        file_path='/Users/luohao163/PycharmProjects/PIR_jd/dataset/short_new/sampled_line_data.csv',
        save_path='/Users/luohao163/PycharmProjects/PIR_jd/dataset/short_new/r_seq_data_dense_'
    )

    # 打印数据质量报告
    print("\n=== 数据质量报告 ===")
    print(f"原始数据形状: {report['original_shape']}")
    print(f"清洗后数据形状: {report['cleaned_shape']}")
    # print(f"特征数据形状: {report['feature_shape']}")
    print(f"序列数据形状: {report['sequence_shape']}")
    print(f"目标数据形状: {report['target_shape']}")
    # print(f"通道数量: {len(report['channel_names'])}")
    print(f"序列总数: {report['total_sequences']}")
    for key in report['data_quality_stats']:
        print(f"数据质量统计--{key}: {report['data_quality_stats'][key]}\n")
    # print(f"数据质量统计: {report['data_quality_stats']}")
