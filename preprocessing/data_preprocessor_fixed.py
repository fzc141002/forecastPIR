#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIR数据预处理器 - 修复版
生成正确的监督学习数据格式

关键修复：
1. 输入序列：历史32个时间步的数据
2. 初始预测：PIR输入结果文件中的percentile_value字段
3. 真实目标：根据predict_date在特征表中找到对应的cum_sum_vol_detail值

数据流程：
- input_sequences: 历史时间序列数据 [样本数, seq_len, 特征维度]
- initial_predictions: percentile_value作为初始预测 [样本数, pred_len, 特征维度]
- true_targets: predict_date对应的真实cum_sum_vol_detail值 [样本数, pred_len, 特征维度]
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime


def preprocess_data_for_supervised_learning():
    """
    修复版数据预处理 - 生成监督学习数据

    关键修复：
    1. 使用真实的未来值作为监督目标
    2. percentile_value作为初始预测
    3. predict_date对应的cum_sum_vol_detail作为真实目标
    """

    print("=== PIR监督学习数据预处理开始 ===")
    print("关键修复：生成包含真实目标值的监督学习数据")

    # 创建必要的目录
    base_dir = os.getcwd()  # 使用相对路径
    data_dir = os.path.join(base_dir, 'data')
    results_dir = os.path.join(base_dir, 'results')

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"数据目录: {data_dir}")
    print(f"结果目录: {results_dir}")

    # 步骤1: 读取原始特征数据
    print("\n步骤1: 读取原始特征数据")

    # 检查现有的特征文件
    features_file = os.path.join(data_dir, 'PIR_feature.csv')
    if not os.path.exists(features_file):
        print(f"特征文件不存在: {features_file}")
        print("请先运行原始的data_preprocessor.py生成特征文件")
        return False

    print(f"读取特征文件: {features_file}")
    features_df = pd.read_csv(features_file)
    print(f"特征数据形状: {features_df.shape}")
    print(f"特征数据列: {features_df.columns.tolist()}")

    # 确保日期格式正确并添加时间特征
    features_df['line_date'] = pd.to_datetime(features_df['line_date'])

    # 添加时间特征：weekday和day_of_month
    if 'weekday' not in features_df.columns:
        features_df['weekday'] = features_df['line_date'].dt.weekday + 1  # 周一=1, 周日=7
    if 'day_of_month' not in features_df.columns:
        features_df['day_of_month'] = features_df['line_date'].dt.day  # 1-31

    # 步骤2: 读取PIR输入结果文件
    print("\n步骤2: 读取PIR输入结果文件")

    # 尝试多个可能的结果文件路径
    possible_results_files = [
        os.path.join('data', 'PIR输入结果.csv'),
        'PIR输入结果.csv',
        os.path.join('..', 'PIR输入结果.csv')
    ]

    results_file = None
    for file_path in possible_results_files:
        if os.path.exists(file_path):
            results_file = file_path
            break

    if results_file is None:
        print(f"PIR输入结果文件未找到，请检查以下路径:")
        for file_path in possible_results_files:
            print(f"   - {file_path}")
        return False

    print(f"读取结果文件: {results_file}")
    results_df = pd.read_csv(results_file)
    print(f"结果数据形状: {results_df.shape}")
    print(f"结果数据列: {results_df.columns.tolist()}")

    # 检查必要的列
    required_result_columns = ['line_code', 'dt', 'percentile_value', 'predict_date']
    missing_columns = [col for col in required_result_columns if col not in results_df.columns]
    if missing_columns:
        print(f"结果文件缺少必要的列: {missing_columns}")
        print(f"实际列: {results_df.columns.tolist()}")
        return False

    # 确保日期格式正确
    results_df['predict_date'] = pd.to_datetime(results_df['predict_date'])

    # 步骤3: 生成监督学习数据
    print("\n步骤3: 生成监督学习数据")

    # 数据统计
    print(f"\n数据统计:")
    print(f"   特征数据唯一(line_code, dt)组合: {len(features_df[['line_code', 'dt']].drop_duplicates())}")
    print(f"   结果数据唯一(line_code, dt)组合: {len(results_df[['line_code', 'dt']].drop_duplicates())}")

    # 创建复合键进行匹配
    features_df['composite_key'] = features_df['line_code'].astype(str) + '_' + features_df['dt'].astype(str)
    results_df['composite_key'] = results_df['line_code'].astype(str) + '_' + results_df['dt'].astype(str)

    # 找到共同的复合键
    common_keys = set(features_df['composite_key'].unique()) & set(results_df['composite_key'].unique())
    print(f"   共同的(line_code, dt)组合: {len(common_keys)}")

    if len(common_keys) == 0:
        print("没有找到共同的(line_code, dt)组合!")
        return False

    # 准备存储数据
    input_sequences = []
    initial_predictions = []
    true_targets = []
    valid_keys = []

    seq_len = 32  # 历史序列长度
    pred_len = 1  # 预测长度

    print(f"\n开始处理 {len(common_keys)} 个样本...")
    processed_count = 0
    failed_count = 0

    for i, composite_key in enumerate(common_keys):
        if i % 1000 == 0:
            print(f"   处理进度: {i}/{len(common_keys)} (成功: {processed_count}, 失败: {failed_count})")

        # 解析复合键
        line_code, dt = composite_key.split('_', 1)

        # 获取该组合的特征数据
        sample_features = features_df[features_df['composite_key'] == composite_key].copy()
        sample_result = results_df[results_df['composite_key'] == composite_key]

        if len(sample_features) == 0 or len(sample_result) == 0:
            failed_count += 1
            continue

        # 按日期排序特征数据
        sample_features = sample_features.sort_values('line_date')

        # 检查是否有足够的历史数据
        if len(sample_features) < seq_len:
            failed_count += 1
            continue

        # 获取结果数据
        result_row = sample_result.iloc[0]
        percentile_value = result_row['percentile_value']  # 初始预测
        predict_date = result_row['predict_date']  # 预测日期

        # 关键修复：查找真实目标值
        # 在特征数据中查找 line_code相同且line_date等于predict_date的行
        target_row = features_df[
            (features_df['line_code'] == line_code) &
            (features_df['line_date'] == predict_date)
            ]

        if len(target_row) == 0:
            # 如果找不到精确匹配的日期，尝试找最接近的日期
            line_features = features_df[features_df['line_code'] == line_code].copy()
            if len(line_features) > 0:
                line_features['date_diff'] = abs((line_features['line_date'] - predict_date).dt.days)
                closest_row = line_features.loc[line_features['date_diff'].idxmin()]
                true_target_value = closest_row['cum_sum_vol_detail']
            else:
                failed_count += 1
                continue
        else:
            true_target_value = target_row['cum_sum_vol_detail'].iloc[0]

        # 提取历史序列 (最后seq_len个时间步)
        feature_columns = ['cum_sum_vol_detail', 'upstream_volume_detail', 'weekday', 'day_of_month']
        if len(sample_features) >= seq_len:
            # 取最后seq_len个时间步
            sequence_data = sample_features[feature_columns].values[-seq_len:]
        else:
            # 如果数据不够，用第一个值填充
            sequence_data = sample_features[feature_columns].values
            padding_needed = seq_len - len(sequence_data)
            padding = np.repeat(sequence_data[:1], padding_needed, axis=0)
            sequence_data = np.vstack([padding, sequence_data])

        # 关键数据组装
        # 1. 输入序列：历史32个时间步
        input_sequences.append(sequence_data)

        # 2. 初始预测：percentile_value (需要扩展到4个特征维度)
        # 假设percentile_value对应cum_sum_vol_detail，其他特征用最后一个历史值
        last_features = sequence_data[-1].copy()
        last_features[0] = percentile_value  # 替换cum_sum_vol_detail
        initial_pred = np.array([last_features])  # [1, 4]
        initial_predictions.append(initial_pred)

        # 3. 真实目标：predict_date对应的cum_sum_vol_detail
        true_target = last_features.copy()
        true_target[0] = true_target_value  # 替换cum_sum_vol_detail为真实值
        true_target_array = np.array([true_target])  # [1, 4]
        true_targets.append(true_target_array)

        # 保存键值信息
        key_info = {
            'line_code': line_code,
            'dt': dt,
            'composite_key': composite_key,
            'predict_date': predict_date.strftime('%Y-%m-%d'),
            'percentile_value': percentile_value,
            'true_target_value': true_target_value
        }
        valid_keys.append(key_info)

        processed_count += 1

    print(f"\n数据处理完成:")
    print(f"   成功处理: {processed_count} 个样本")
    print(f"   处理失败: {failed_count} 个样本")

    if processed_count == 0:
        print("没有成功处理任何样本!")
        return False

    # 转换为numpy数组
    input_sequences_array = np.array(input_sequences)
    initial_predictions_array = np.array(initial_predictions)
    true_targets_array = np.array(true_targets)

    print(f"\n最终数据形状:")
    print(f"   输入序列 (历史数据): {input_sequences_array.shape}")
    print(f"   初始预测 (percentile_value): {initial_predictions_array.shape}")
    print(f"   真实目标 (真实cum_sum_vol_detail): {true_targets_array.shape}")

    # 数据质量检查
    print(f"\n数据质量检查:")
    print(f"   输入序列范围: [{input_sequences_array.min():.2f}, {input_sequences_array.max():.2f}]")
    print(f"   初始预测范围: [{initial_predictions_array.min():.2f}, {initial_predictions_array.max():.2f}]")
    print(f"   真实目标范围: [{true_targets_array.min():.2f}, {true_targets_array.max():.2f}]")

    # 步骤4: 保存监督学习数据
    print("\n步骤4: 保存监督学习数据")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存文件
    input_file = os.path.join(results_dir, f'supervised_input_sequences_{timestamp}.npy')
    initial_pred_file = os.path.join(results_dir, f'supervised_initial_predictions_{timestamp}.npy')
    true_target_file = os.path.join(results_dir, f'supervised_true_targets_{timestamp}.npy')
    mapping_file = os.path.join(results_dir, f'supervised_mapping_{timestamp}.csv')

    # 同时保存为标准文件名（覆盖旧版本）
    standard_input_file = os.path.join(results_dir, 'pir_input_sequences_supervised.npy')
    standard_initial_file = os.path.join(results_dir, 'pir_initial_predictions_supervised.npy')
    standard_target_file = os.path.join(results_dir, 'pir_true_targets_supervised.npy')
    standard_mapping_file = os.path.join(results_dir, 'pir_mapping_supervised.csv')

    # 保存numpy数组
    np.save(input_file, input_sequences_array)
    np.save(initial_pred_file, initial_predictions_array)
    np.save(true_target_file, true_targets_array)

    np.save(standard_input_file, input_sequences_array)
    np.save(standard_initial_file, initial_predictions_array)
    np.save(standard_target_file, true_targets_array)

    # 保存映射关系
    mapping_df = pd.DataFrame(valid_keys)
    mapping_df.to_csv(mapping_file, index=False, encoding='utf-8')
    mapping_df.to_csv(standard_mapping_file, index=False, encoding='utf-8')

    print("监督学习数据保存完成:")
    print(f"   带时间戳的文件:")
    print(f"      - {input_file}")
    print(f"      - {initial_pred_file}")
    print(f"      - {true_target_file}")
    print(f"      - {mapping_file}")
    print(f"   标准文件名:")
    print(f"      - {standard_input_file}")
    print(f"      - {standard_initial_file}")
    print(f"      - {standard_target_file}")
    print(f"      - {standard_mapping_file}")

    # 创建测试样本
    print("\n创建测试样本...")
    test_size = min(100, len(input_sequences_array))
    test_indices = np.random.choice(len(input_sequences_array), test_size, replace=False)

    test_input = input_sequences_array[test_indices]
    test_initial = initial_predictions_array[test_indices]
    test_target = true_targets_array[test_indices]

    test_input_file = os.path.join(results_dir, 'test_input_sequences.npy')
    test_initial_file = os.path.join(results_dir, 'test_initial_predictions.npy')
    test_target_file = os.path.join(results_dir, 'test_true_targets.npy')

    np.save(test_input_file, test_input)
    np.save(test_initial_file, test_initial)
    np.save(test_target_file, test_target)

    print(f"测试样本创建完成:")
    print(f"   样本数量: {test_size}")
    print(f"   - {test_input_file}")
    print(f"   - {test_initial_file}")
    print(f"   - {test_target_file}")

    print(f"\n=== PIR监督学习数据预处理完成! === ")
    print(f"数据摘要:")
    print(f"总样本数: {processed_count}")
    print(f"输入序列: {input_sequences_array.shape}")
    print(f"初始预测: {initial_predictions_array.shape}")
    print(f"真实目标: {true_targets_array.shape}")
    print(f"现在可以进行真正的监督学习训练了!")

    return {
        'success': True,
        'samples_processed': processed_count,
        'data_files': {
            'input_sequences': standard_input_file,
            'initial_predictions': standard_initial_file,
            'true_targets': standard_target_file,
            'mapping': standard_mapping_file,
            'test_input': test_input_file,
            'test_initial': test_initial_file,
            'test_targets': test_target_file
        }
    }


if __name__ == "__main__":
    print("开始PIR监督学习数据预处理...")
    result = preprocess_data_for_supervised_learning()

    if result and result.get('success', False):
        print(f"\n数据预处理成功完成!")
        print(f"处理了 {result['samples_processed']} 个样本")
        print(f"数据文件已保存到 preprocessing/results/ 目录")
        print(f"现在可以运行修复版的PIR神经网络训练了!")
    else:
        print(f"\n数据预处理失败，请检查输入文件和数据格式!")