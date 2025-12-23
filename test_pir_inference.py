#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PIR模型推理测试脚本
用于测试pir_inference_dual_input.py的功能
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_sample_data():
    """创建示例测试数据"""
    print("创建示例测试数据...")
    
    # 1. 创建示例特征数据
    sample_features = []
    base_date = datetime(2025, 11, 1)
    
    for line_code in ['R2511144060514', 'R2511144423516']:
        for dt in ['2025-12-08']:
            for i in range(50):  # 创建50天的历史数据
                date = base_date + timedelta(days=i)
                sample_features.append({
                    'line_code': line_code,
                    'dt': dt,
                    'line_date': date.strftime('%Y-%m-%d'),
                    'cum_sum_vol_detail': np.random.uniform(10, 30),
                    'upstream_volume_detail': np.random.uniform(5, 20),
                })
    
    features_df = pd.DataFrame(sample_features)
    features_df.to_csv('test_features.csv', index=False, encoding='utf-8')
    print(f"创建特征文件: test_features.csv ({len(features_df)} 行)")
    
    # 2. 创建示例预测数据
    sample_predictions = []
    
    for line_code in ['R2511144060514', 'R2511144423516']:
        sample_predictions.append({
            'line_code': line_code,
            'predict_date': '2025-12-07',
            'percentile_value': np.random.uniform(15, 25),
            'lower_limit': np.random.uniform(10, 20),
            'upper_limit': np.random.uniform(20, 30),
            'distribution': '[]',
            'pre_compute_volume': np.random.uniform(15, 25),
            'last_info': np.random.uniform(15, 25),
            'create_time': '2025-12-08 00:00:00',
            'dt': '2025-12-08'
        })
    
    predictions_df = pd.DataFrame(sample_predictions)
    predictions_df.to_csv('test_predictions.csv', index=False, encoding='utf-8')
    print(f"创建预测文件: test_predictions.csv ({len(predictions_df)} 行)")
    
    return 'test_features.csv', 'test_predictions.csv'


def test_pir_inference():
    """测试PIR推理功能"""
    print("=== PIR模型推理测试 ===")
    
    try:
        # 1. 创建测试数据
        features_file, predictions_file = create_sample_data()
        
        # 2. 导入推理引擎
        from pir_inference_dual_input import PIRDualInputInferenceEngine
        
        # 3. 创建推理引擎
        print("\n初始化PIR推理引擎...")
        engine = PIRDualInputInferenceEngine()
        
        # 4. 执行推理
        print("\n开始推理测试...")
        output_file = 'test_pir_output.csv'
        result_path = engine.process_dual_csv(features_file, predictions_file, output_file)
        
        # 5. 检查结果
        if os.path.exists(result_path):
            result_df = pd.read_csv(result_path)
            print(f"\n✅ 测试成功！")
            print(f"输出文件: {result_path}")
            print(f"输出数据形状: {result_df.shape}")
            print(f"输出数据列: {result_df.columns.tolist()}")
            
            # 显示前几行结果
            print(f"\n前3行结果预览:")
            print(result_df.head(3).to_string())
            
            return True
        else:
            print(f"❌ 测试失败：输出文件不存在")
            return False
            
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # 清理测试文件
        for file in ['test_features.csv', 'test_predictions.csv']:
            if os.path.exists(file):
                os.remove(file)
                print(f"清理测试文件: {file}")


def test_with_real_data():
    """使用真实数据进行测试"""
    print("=== 使用真实数据测试 ===")
    
    features_path = "preprocessing/data/PIR_feature.csv"
    predictions_path = "preprocessing/data/PIR输入结果.csv"
    
    if not os.path.exists(features_path):
        print(f"❌ 特征文件不存在: {features_path}")
        return False
        
    if not os.path.exists(predictions_path):
        print(f"❌ 预测文件不存在: {predictions_path}")
        return False
    
    try:
        # 导入推理引擎
        from pir_inference_dual_input import PIRDualInputInferenceEngine
        
        # 创建推理引擎
        print("初始化PIR推理引擎...")
        engine = PIRDualInputInferenceEngine()
        
        # 执行推理
        print("开始真实数据推理...")
        output_file = 'real_data_pir_output.csv'
        result_path = engine.process_dual_csv(features_path, predictions_path, output_file)
        
        # 检查结果
        if os.path.exists(result_path):
            result_df = pd.read_csv(result_path)
            print(f"\n✅ 真实数据测试成功！")
            print(f"输出文件: {result_path}")
            print(f"输出数据形状: {result_df.shape}")
            
            # 统计改进情况
            if 'pir_improvement_percentage' in result_df.columns:
                improvements = result_df['pir_improvement_percentage']
                positive_count = len(improvements[improvements > 0])
                print(f"改进样本数: {positive_count}/{len(improvements)} ({positive_count/len(improvements)*100:.1f}%)")
                print(f"平均改进: {improvements.mean():.2f}%")
            
            return True
        else:
            print(f"❌ 真实数据测试失败：输出文件不存在")
            return False
            
    except Exception as e:
        print(f"❌ 真实数据测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("PIR模型推理测试开始...")
    
    # 测试1: 使用示例数据
    print("\n" + "="*50)
    test1_success = test_pir_inference()
    
    # 测试2: 使用真实数据（如果存在）
    print("\n" + "="*50)
    test2_success = test_with_real_data()
    
    # 总结
    print("\n" + "="*50)
    print("测试总结:")
    print(f"示例数据测试: {'✅ 成功' if test1_success else '❌ 失败'}")
    print(f"真实数据测试: {'✅ 成功' if test2_success else '❌ 失败'}")
    
    if test1_success or test2_success:
        print("\n🎉 PIR推理脚本可以正常工作！")
        print("\n使用方法:")
        print("python pir_inference_dual_input.py --features_csv PIR_feature.csv --predictions_csv PIR输入结果.csv --output_csv output_with_pir.csv")
    else:
        print("\n❌ 推理脚本存在问题，请检查错误信息")