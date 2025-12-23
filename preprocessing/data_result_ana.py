import pandas as pd

# 读取数据
a = pd.read_csv('/Users/niebing3/Downloads/PIR结果对比_20251222143933_niebing3_保密信息_请勿外传.csv')
b = pd.read_csv('/Users/niebing3/Downloads/test_output_with_pir_optimized_1222 (3).csv')

# 选择需要的列
a = a[['line_code','line_date','cum_sum_vol_detail']]
b = b[['line_code','predict_date','pir_enhanced_value','percentile_value']]

# 重命名列以便合并 - A表用line_date，B表用predict_date
a_renamed = a.rename(columns={'line_date': 'date_key'})
b_renamed = b.rename(columns={'predict_date': 'date_key'})

# 基于line_code和date_key进行合并
result = pd.merge(a_renamed, b_renamed, on=['line_code', 'date_key'], how='left', suffixes=('_a', '_b'))

# 保存结果
result.to_csv('final_0506.csv', index=False, encoding='gbk')

print(f"合并完成!")
print(f"A表数据量: {len(a)}")
print(f"B表数据量: {len(b)}")
print(f"合并后数据量: {len(result)}")
print(f"成功匹配的行数: {len(result.dropna())}")

# =================== 计算1-wMAPE ===================
import numpy as np

# 去除包含空值的行
print(f"\n开始计算1-wMAPE...")
result_clean = result.dropna()
print(f"去除空值后的数据量: {len(result_clean)}")

if len(result_clean) > 0:
    # 提取真实值和预测值
    actual_values = result_clean['cum_sum_vol_detail']  # 真实值
    pir_predictions = result_clean['pir_enhanced_value']  # PIR增强预测值
    original_predictions = result_clean['percentile_value']  # 原始预测值
    
    # 计算wMAPE (加权平均绝对百分比误差)
    def calculate_wmape(actual, predicted):
        """
        计算wMAPE (加权平均绝对百分比误差)
        wMAPE = sum(|actual - predicted|) / sum(|actual|) * 100
        """
        numerator = np.sum(np.abs(actual - predicted))
        denominator = np.sum(np.abs(actual))
        
        if denominator == 0:
            return np.inf
        
        wmape = (numerator / denominator) * 100
        return wmape
    
    # 计算PIR增强预测的wMAPE
    wmape_pir = calculate_wmape(actual_values, pir_predictions)
    
    # 计算原始预测的wMAPE
    wmape_original = calculate_wmape(actual_values, original_predictions)
    
    # 计算1-wMAPE (准确率)
    accuracy_pir = 1 - (wmape_pir / 100)
    accuracy_original = 1 - (wmape_original / 100)
    
    # 计算改进程度
    wmape_improvement = wmape_original - wmape_pir
    accuracy_improvement = accuracy_pir - accuracy_original
    
    # 输出结果
    print(f"\n=============== 1-wMAPE 计算结果 ===============")
    print(f"原始预测 (percentile_value):")
    print(f"  wMAPE: {wmape_original:.4f}%")
    print(f"  1-wMAPE (准确率): {accuracy_original:.4f} ({accuracy_original*100:.2f}%)")
    
    print(f"\nPIR增强预测 (pir_enhanced_value):")
    print(f"  wMAPE: {wmape_pir:.4f}%")
    print(f"  1-wMAPE (准确率): {accuracy_pir:.4f} ({accuracy_pir*100:.2f}%)")
    
    print(f"\n改进效果:")
    print(f"  wMAPE改进: {wmape_improvement:.4f}% (负值表示改进)")
    print(f"  准确率提升: {accuracy_improvement:.4f} ({accuracy_improvement*100:.2f}%)")
    
    if wmape_improvement > 0:
        print(f"  ✅ PIR模型表现更好，wMAPE降低了 {wmape_improvement:.4f}%")
    elif wmape_improvement < 0:
        print(f"  ❌ 原始模型表现更好，PIR模型wMAPE增加了 {abs(wmape_improvement):.4f}%")
    else:
        print(f"  ➖ 两个模型表现相同")
    
    # 保存详细统计结果
    stats_result = {
        'metric': ['wMAPE_original', 'wMAPE_pir', '1-wMAPE_original', '1-wMAPE_pir',
                  'wMAPE_improvement', 'accuracy_improvement'],
        'value': [wmape_original, wmape_pir, accuracy_original, accuracy_pir,
                 wmape_improvement, accuracy_improvement]
    }
    
    stats_df = pd.DataFrame(stats_result)
    stats_df.to_csv('wmape_statistics.csv', index=False, encoding='gbk')
    print(f"\n详细统计结果已保存到: wmape_statistics.csv")
    
else:
    print("❌ 没有有效数据进行1-wMAPE计算!")

print(f"\n=============== 分析完成 ===============")