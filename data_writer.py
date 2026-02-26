#!/usr/bin/env python3.9
# -*- coding: utf-8 -*-
from pyspark.sql import SparkSession
from pyspark.sql.types import *
import pandas as pd
import argparse
from datetime import datetime
import os

# 模块级schema定义，避免重复创建
COMBINED_DATA_SCHEMA = StructType([
    StructField("line_code", StringType(), True),
    StructField("line_date", StringType(), True),
    StructField("depart_time", StringType(), True),
    StructField("line_type", StringType(), True),
    StructField("business_type", StringType(), True),
    StructField("volume_detail", DoubleType(), True),
    StructField("linked_volume_detail", DoubleType(), True),
    StructField("site_name", StringType(), True),
    StructField("forecast_value", DoubleType(), True),
    StructField("real_value", DoubleType(), True),
    StructField("month", DoubleType(), True),
    StructField("day", DoubleType(), True),
    StructField("dayofweek", DoubleType(), True),
    StructField("quarter", DoubleType(), True),
    StructField("is_weekend", DoubleType(), True),
    StructField("dt", StringType(), True),
    StructField("hour", StringType(), True)
])

RESULTS_SCHEMA = StructType([
    StructField("line_code", StringType(), True),
    StructField("pre_date", StringType(), True),
    StructField("depart_time", StringType(), True),
    StructField("volume_detail", DoubleType(), True),
    StructField("linked_volume_detail", DoubleType(), True),
    StructField("forecast_value", DoubleType(), True),
    StructField("hours_to_prediction", IntegerType(), True),
    StructField("create_time'", StringType(), True),
    StructField("dt", StringType(), True),
    StructField("hour", StringType(), True)
])

def write_combined_data_to_hive(spark, df):
    """优化的数据写入函数 - 使用缓存schema和批量配置"""

    # 批量添加分区列
    current_time = datetime.now()
    df['dt'] = current_time.strftime('%Y-%m-%d')
    df['hour'] = current_time.strftime('%H')
    
    # 直接使用缓存的schema
    spark_df = spark.createDataFrame(df.values.tolist(),schema=COMBINED_DATA_SCHEMA)

    # 优化的写入方式
    spark_df.write.mode("overwrite") \
            .insertInto("app.app_cust_aid_pir_feature_with_multi_det_d")


def write_results_to_hive(spark, df):
    """优化的结果数据写入函数"""

    # 批量添加分区列
    current_time = datetime.now()
    df['create_time'] = current_time.strftime('%Y-%m-%d %H:%M:%S')
    df['dt'] = current_time.strftime('%Y-%m-%d')
    df['hour'] = current_time.strftime('%H')
    
    # 直接使用缓存的schema
    spark_df = spark.createDataFrame(df, schema=RESULTS_SCHEMA)
    
    # 优化的写入方式
    spark_df.write.mode("overwrite") \
            .insertInto("app.app_cust_aid_pir_result_with_multi_det_d")


if __name__ == "__main__":

    os.environ["SPARK_SERVICE_IP_SUPPORT"] = "true"
    os.environ["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"

    spark = SparkSession.builder \
        .appName("write_data") \
        .config("spark.executor.memory", "4g") \
        .config("spark.executor.cores", "2") \
        .config("spark.executor.instances", "10") \
        .config("spark.driver.memory", "2g") \
        .config("spark.dynamicAllocation.enabled", "false") \
        .config("spark.sql.shuffle.partitions", "200") \
        .enableHiveSupport() \
        .getOrCreate()

    spark.sql("set hive.exec.dynamic.partition=true")
    spark.sql("set hive.exec.dynamic.partition.mode=nonstrict")
    spark.conf.set("spark.sql.sources.partitionOverwriteMode", "dynamic")

    parser = argparse.ArgumentParser(description="Write data to Hive tables")

    default_base_date = datetime.now()
    default_base_date_str = default_base_date.strftime('%Y-%m-%d')
    default_combined_data_input = "/media/cfs/luohao163/test_aiflow2/PIR_V2/dataset/line_seqdata/combined_data.csv"
    default_predict_results_input = "/media/cfs/luohao163/test_aiflow2/PIR_V2/dataset/line_seqdata/predictions.csv"

    parser.add_argument("--datetime", type=str, default=default_base_date_str,
                       help="Base date for processing")
    parser.add_argument("--combined_data_input", type=str, default=default_combined_data_input,
                       help="Path to combined data CSV file")
    parser.add_argument("--result_data_input", type=str, default=default_predict_results_input,
                       help="Path to predictions CSV file")

    args = parser.parse_args()

    try:
        print("Reading combined data from: %s" % args.combined_data_input)
        combined_data_df = pd.read_csv(args.combined_data_input)
        if 'Unnamed: 0' in combined_data_df.columns:
            combined_data_df.drop('Unnamed: 0', axis=1, inplace=True)
            print("Dropped 'Unnamed: 0' column from combined data")
        print("Reading predictions data from: %s" % args.result_data_input)
        result_df = pd.read_csv(args.result_data_input)
        
        if 'Unnamed: 0' in result_df.columns:
            result_df.drop('Unnamed: 0', axis=1, inplace=True)
            print("Dropped 'Unnamed: 0' column from predictions data")
        print("将模型输入数据写入hive表中...")
        selected_combined_columns = [
            "line_code", "line_date", "depart_time", "line_type", "business_type",
            "volume_detail", "linked_volume_detail", "site_name", "forecast_value",
            "real_value", "month", "day", "dayofweek", "quarter", "is_weekend"
        ]
        combined_data_df_selected = combined_data_df.loc[:, selected_combined_columns]
        write_combined_data_to_hive(spark, combined_data_df_selected)
        print("模型输入数据写入完成")
        
        print("将预测结果写入hive表中...")
        selected_result_columns = [
            "line_code", "pre_date", "depart_time", "volume_detail",
            "linked_volume_detail", "forecast_value", "hours_to_prediction"
        ]
        result_df_selected = result_df.loc[:, selected_result_columns]
        write_results_to_hive(spark, result_df_selected)
        print("预测结果写入完成")

    except Exception as e:
        print("Error occurred: %s" % str(e))
        raise
    finally:
        spark.stop()
        print("Spark session stopped")