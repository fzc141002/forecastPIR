#!/usr/bin/env python3
"""
线路数据采样器
从line_data.csv中随机采样指定数量的line_code数据
"""

import pandas as pd
import numpy as np
import argparse
from typing import Optional


class LineDataSampler:
    """线路数据采样器"""
    
    def __init__(self, input_file: str = 'line_data.csv', output_file: str = 'sampled_line_data.csv'):
        """
        初始化采样器
        
        Args:
            input_file: 输入文件路径
            output_file: 输出文件路径
        """
        self.input_file = input_file
        self.output_file = output_file
        
    def load_data(self) -> pd.DataFrame:
        """加载数据"""
        try:
            df = pd.read_csv(self.input_file)
            print(f"原始数据形状: {df.shape}")
            print(f"列名: {list(df.columns)}")
            return df
        except FileNotFoundError:
            print(f"错误: 文件 {self.input_file} 不存在")
            raise
        except Exception as e:
            print(f"数据加载失败: {e}")
            raise
    
    def sample_by_line_code(self, df: pd.DataFrame, n_lines: int = 20, random_state: Optional[int] = None) -> pd.DataFrame:
        """
        按line_code随机采样数据
        
        Args:
            df: 原始数据DataFrame
            n_lines: 要采样的line_code数量
            random_state: 随机种子，用于结果可重现
            
        Returns:
            采样后的数据DataFrame
        """
        if 'line_code' not in df.columns:
            raise ValueError("数据中不存在 'line_code' 列")
        
        # 获取所有唯一的line_code
        unique_lines = df['line_code'].unique()
        print(f"总共有 {len(unique_lines)} 个不同的 line_code")
        
        if n_lines > len(unique_lines):
            print(f"警告: 请求的line_code数量({n_lines})超过可用数量({len(unique_lines)})")
            n_lines = len(unique_lines)
        
        # 随机选择line_code
        if random_state is not None:
            np.random.seed(random_state)
        
        selected_lines = np.random.choice(unique_lines, size=n_lines, replace=False)
        print(f"随机选择的line_code: {sorted(selected_lines)}")
        
        # 筛选数据
        sampled_df = df[df['line_code'].isin(selected_lines)].copy()
        print(f"采样后数据形状: {sampled_df.shape}")
        
        # 统计每个line_code的数据量
        line_counts = sampled_df['line_code'].value_counts()
        print(f"\n每个line_code的数据量:")
        for line, count in line_counts.items():
            print(f"  {line}: {count} 条记录")
        
        return sampled_df
    
    def sample_by_proportion(self, df: pd.DataFrame, proportion: float = 0.1, random_state: Optional[int] = None) -> pd.DataFrame:
        """
        按比例采样line_code数据
        
        Args:
            df: 原始数据DataFrame
            proportion: 采样比例 (0-1之间)
            random_state: 随机种子
            
        Returns:
            采样后的数据DataFrame
        """
        if not 0 < proportion <= 1:
            raise ValueError("比例必须在0到1之间")
        
        unique_lines = df['line_code'].unique()
        n_lines = max(1, int(len(unique_lines) * proportion))
        
        return self.sample_by_line_code(df, n_lines, random_state)
    
    def sample_by_date_range(self, df: pd.DataFrame, start_date: str, end_date: str, n_lines: int = 20) -> pd.DataFrame:
        """
        在指定日期范围内采样数据
        
        Args:
            df: 原始数据DataFrame
            start_date: 开始日期 (YYYY-MM-DD格式)
            end_date: 结束日期 (YYYY-MM-DD格式)
            n_lines: 要采样的line_code数量
            
        Returns:
            采样后的数据DataFrame
        """
        if 'line_date' not in df.columns:
            raise ValueError("数据中不存在 'line_date' 列")
        
        # 转换日期列
        df['line_date'] = pd.to_datetime(df['line_date'])
        
        # 筛选日期范围
        date_mask = (df['line_date'] >= start_date) & (df['line_date'] <= end_date)
        date_filtered_df = df[date_mask].copy()
        
        print(f"日期范围筛选后数据形状: {date_filtered_df.shape}")
        
        if len(date_filtered_df) == 0:
            raise ValueError(f"在日期范围 {start_date} 到 {end_date} 内没有数据")
        
        # 在筛选后的数据中采样line_code
        return date_filtered_df
    
    def save_sampled_data(self, df: pd.DataFrame):
        """保存采样数据"""
        try:
            df.to_csv(self.output_file, index=False)
            print(f"采样数据已保存到: {self.output_file}")
        except Exception as e:
            print(f"保存文件失败: {e}")
            raise
    
    def run_sampling(self, method: str = 'random', **kwargs):
        """
        运行采样流程
        
        Args:
            method: 采样方法 ('random', 'proportion', 'date_range')
            **kwargs: 其他参数
        """
        print("=== 开始线路数据采样 ===")
        
        # 1. 加载数据
        print("1. 加载数据...")
        df = self.load_data()
        
        # 2. 执行采样
        print(f"2. 执行采样 (方法: {method})...")
        if method == 'random':
            sampled_df = self.sample_by_line_code(df, **kwargs)
        elif method == 'proportion':
            sampled_df = self.sample_by_proportion(df, **kwargs)
        elif method == 'date_range':
            sampled_df = self.sample_by_date_range(df, **kwargs)
        else:
            raise ValueError(f"不支持的采样方法: {method}")
        
        # 3. 保存结果
        print("3. 保存采样数据...")
        self.save_sampled_data(sampled_df)
        
        print("=== 采样完成 ===")
        return sampled_df


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='线路数据采样器')
    parser.add_argument('--input', '-i', default='line_data.csv', 
                       help='输入文件路径 (默认: line_data.csv)')
    parser.add_argument('--output', '-o', default='sampled_line_data.csv',
                       help='输出文件路径 (默认: sampled_line_data.csv)')
    parser.add_argument('--method', '-m', choices=['random', 'proportion', 'date_range'], 
                       default='random', help='采样方法 (默认: random)')
    parser.add_argument('--n_lines', '-n', type=int, default=20,
                       help='要采样的line_code数量 (默认: 20)')
    parser.add_argument('--proportion', '-p', type=float, default=0.1,
                       help='采样比例 (0-1之间, 默认: 0.1)')
    parser.add_argument('--start_date', '-s', default='2023-01-01',
                       help='开始日期 (YYYY-MM-DD格式)')
    parser.add_argument('--end_date', '-e', default='2023-12-31',
                       help='结束日期 (YYYY-MM-DD格式)')
    parser.add_argument('--random_seed', '-r', type=int, default=None,
                       help='随机种子，用于结果可重现')
    
    args = parser.parse_args()
    
    # 创建采样器
    sampler = LineDataSampler(args.input, args.output)
    
    try:
        if args.method == 'random':
            sampler.run_sampling(method='random', n_lines=args.n_lines, random_state=args.random_seed)
        elif args.method == 'proportion':
            sampler.run_sampling(method='proportion', proportion=args.proportion, random_state=args.random_seed)
        elif args.method == 'date_range':
            sampler.run_sampling(method='date_range', start_date=args.start_date, 
                               end_date=args.end_date, n_lines=args.n_lines)
    except Exception as e:
        print(f"采样失败: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())