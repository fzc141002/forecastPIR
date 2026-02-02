#!/usr/bin/env python3.9
"""
PIR数据处理器 - 极简版
功能：数据获取、连接、保存
只保留最核心的功能
"""

from pyspark.sql import SparkSession
import argparse
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import os
import sys
import threading
import queue
from functools import partial
from concurrent.futures import ProcessPoolExecutor


# part1 :数据读取部分
def initial_past_book_data(spark, past_start_date, past_end_date):
    """历史委托书信息"""
    try:
        df = spark.sql(f"""
            SELECT
            	line_date,
            	line_code,
            	depart_time,
            	arrive_time,
            	line_type,
            	business_type,
            	start_node_code,
            	end_node_code,
                CASE WHEN volume_detail >=5000
                THEN 113.92
                ELSE volume_detail
                END AS volume_detail,
                linked_volume_detail AS linked_volume_detail
            FROM
            	app.app_dis_moirai_line_linked_det_d
            WHERE
            	dt >= '{past_start_date}'
                AND dt <= '{past_end_date}'	
        """)
        pandas_df = df.toPandas()
        return pandas_df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise


def initial_real_time_book_data(spark, real_time_start_dt, real_time_start_depart, real_time_end_depart):
    """实时委托书信息"""
    sql = f"""
        WITH
        	multiple_items AS
        	(
        		SELECT
        			trans_job_code
        		FROM
        			app.app_tfc_vrp_trans_book_bill
        		WHERE
        			dt >= '{real_time_start_dt}'
        			AND status IN(20, 80, 90, 95, 100)
        			AND trans_way != 1
        			AND route_line_code IS NOT NULL
        			AND route_line_code != ''
        			AND begin_node_sub_type_name != 'DP虚拟运作部'
        		GROUP BY
        			trans_job_code
        		HAVING
        			COUNT(DISTINCT trans_job_item_code) > 1
        			AND
        			(
        				COUNT(DISTINCT begin_node_code) > 1
        				OR COUNT(DISTINCT end_node_code) > 1
        			)
        	)
        	,
        	ranked_records AS
        	(
        		SELECT
        			route_line_code,
        			trans_type,
        			business_type,
        			trans_book_code,
        			CASE
        				WHEN carrier_type = '1'
        				THEN real_vehicle_type
        				ELSE vehicle_type
        			END AS vehicle_type,
        			begin_node_code,
        			end_node_code,
                    begin_node_name,
        			status,
                    compute_volume,
        			ROW_NUMBER() OVER(PARTITION BY trans_book_code ORDER BY update_time DESC,
        			CASE
        				WHEN status IN(20, 80, 90, 95, 100)
        				THEN 0
        				ELSE 1
        			END) AS rn
        		FROM
        			app.app_tfc_vrp_trans_book_bill tb
        		WHERE
        			tb.dt >= '{real_time_start_dt}'
        			AND begin_org_code IN(3, 645, 10, 4, 6, 600, 611)
        			AND trans_type IN(1, 2, 40)
        			AND business_type IN(11, 14)
        			AND trans_way != 1
        			AND route_line_code IS NOT NULL
        			AND route_line_code != ''
        			AND begin_node_sub_type_name != 'DP虚拟运作部'
        			AND trans_job_code NOT IN
        			(
        				SELECT trans_job_code FROM multiple_items
        			)
        	)
        	,
        	final_records AS
        	(
        		SELECT
        			route_line_code,
        			trans_type,
        			business_type,
        			trans_book_code,
        			MAX(vehicle_type) AS vehicle_type,
        			MAX(begin_node_code) AS begin_node_code,
        			MAX(end_node_code) AS end_node_code,
                    MAX(begin_node_name) AS begin_node_name,
                    SUM(compute_volume) AS compute_volume
        		FROM
        			(
        				SELECT
        					route_line_code,
        					trans_type,
        					business_type,
        					trans_book_code,
        					vehicle_type,
        					begin_node_code,
        					end_node_code,
                            begin_node_name,
        					status,
                            compute_volume
        				FROM
        					ranked_records
        				WHERE
        					rn = 1
        			)
        		WHERE
        			status IN(20, 80, 90, 95, 100)
        		GROUP BY
        			route_line_code,
        			trans_type,
        			business_type,
        			trans_book_code
        	)
        	,
        	extend_book_info AS
        	(
        		SELECT
        			trans_book_code,
        			plan_depart_time,
        			plan_arrive_time
        		FROM
        			(
        				SELECT
        					trans_book_code,
        					plan_depart_time,
        					plan_arrive_time,
        					ROW_NUMBER() OVER(PARTITION BY trans_book_code ORDER BY update_time DESC) AS rn
        				FROM
        					app.app_tfc_vrp_trans_book_extend
        				WHERE
        					dt >= '{real_time_start_dt}'
        			)
        		WHERE
        			rn = 1
        	)
        	,
        	mid_info AS
        	(
        		SELECT
        			tb.route_line_code,
        			tb.trans_type,
        			tb.business_type,
        			tb.begin_node_code,
        			tb.end_node_code,
                    tb.begin_node_name,
        			tb.depart_ts,
        			tb.arrive_ts,
        			tb.depart_dt,
        			tb.depart_time,
        			tb.arrive_time,
                    tb.compute_volume
        		FROM
        			(
        				SELECT
        					final.route_line_code,
        					final.trans_type,
        					final.business_type,
        					final.vehicle_type,
        					final.begin_node_code,
        					final.end_node_code,
                            final.begin_node_name,
                            final.compute_volume,
        					extend.plan_depart_time,
        					extend.plan_arrive_time,
        					CAST(extend.plan_depart_time AS TIMESTAMP) AS depart_ts,
        					CAST(extend.plan_arrive_time AS TIMESTAMP) AS arrive_ts,
        					SUBSTR(extend.plan_depart_time, 1, 10) AS depart_dt,
        					SUBSTR(extend.plan_depart_time, 12, 19) AS depart_time,
        					SUBSTR(extend.plan_arrive_time, 12, 19) AS arrive_time
        				FROM
        					final_records final
        				LEFT JOIN extend_book_info extend
        				ON
        					final.trans_book_code = extend.trans_book_code
        			)
        			tb

        	)
        	,
        	mid_info_grouped AS
        	(
        		SELECT
        			route_line_code,
        			depart_dt,
        			MAX(trans_type) AS trans_type,
        			MAX(business_type) AS business_type,
        			MAX(begin_node_code) AS begin_node_code,
        			MAX(end_node_code) AS end_node_code,
                    MAX(begin_node_name) AS begin_node_name,
        			MAX(depart_ts) AS depart_ts,
        			MAX(arrive_ts) AS arrive_ts,
        			MAX(depart_time) AS depart_time,
        			MAX(arrive_time) AS arrive_time,
        			SUM(COALESCE(compute_volume, 0)) AS volume_detail
        		FROM
        			mid_info
        		GROUP BY
        			route_line_code,
        			depart_dt
        	)
        	,
        	-- 先计算时间差，再筛选
        	upstream_links_with_diff AS
        	(
        		SELECT
        			d.route_line_code AS downstream_line_code,
        			d.depart_dt AS downstream_depart_dt,
        			u.route_line_code AS upstream_line_code,
        			u.volume_detail AS upstream_book_volume,
        			u.depart_dt AS upstream_depart_dt,
        			u.depart_time AS upstream_depart_time,
        			u.arrive_time AS upstream_arrive_time,
        			(UNIX_TIMESTAMP(d.depart_ts) - UNIX_TIMESTAMP(u.arrive_ts)) / 3600 AS hour_diff
        		FROM
        			mid_info_grouped d
        		JOIN mid_info_grouped u
        		ON
        			d.begin_node_code = u.end_node_code
        			AND d.end_node_code <> u.begin_node_code
        	)
        	,
        	-- 然后应用时间条件筛选
        	upstream_links_filtered AS
        	(
        		SELECT
        			*
        		FROM
        			upstream_links_with_diff
        		WHERE
        			-- 时间差在[0,12]小时之间
        			(
        				hour_diff >= 0
        				AND hour_diff <= 12
        			)
        	)
        	,
        	upstream_aggregated AS
        	(
        		SELECT
        			downstream_line_code,
        			downstream_depart_dt,
        			SUM(upstream_book_volume) AS linked_volume_detail,
        			COLLECT_LIST(CONCAT(upstream_line_code, '|', upstream_depart_dt, '|', upstream_depart_time, '|', upstream_arrive_time, '|', CAST(upstream_book_volume AS STRING), '|', CAST(hour_diff AS STRING))) AS upstream_lines_list
        		FROM
        			upstream_links_filtered
        		GROUP BY
        			downstream_line_code,
        			downstream_depart_dt
        	)
        SELECT
        	*
        FROM
        	(
        		SELECT
        			b.route_line_code,
        			b.depart_dt,
        			b.depart_time,
        			b.trans_type,
        			b.business_type,
        			b.volume_detail,
                    b.begin_node_name,
        			COALESCE(u.linked_volume_detail, 0) AS linked_volume_detail,
        			COALESCE(u.upstream_lines_list, ARRAY()) AS upstream_lines_list
        		FROM
        			mid_info_grouped b
        		LEFT JOIN upstream_aggregated u
        		ON
        			b.route_line_code = u.downstream_line_code
        			AND b.depart_dt = u.downstream_depart_dt
        	)
        WHERE
        	depart_dt BETWEEN  '{real_time_start_depart}' AND '{real_time_end_depart}'
        """
    try:
        df = spark.sql(sql)
        pandas_df = df.toPandas()
        return pandas_df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise


def initial_site_forecast_data(spark, site_forecast_start_date, site_forecast_end_date):
    """各场地的预报数据"""
    try:
        # 计算查询的月份范围，避免查询不存在的未来月份分区
        from datetime import datetime
        start_date = datetime.strptime(site_forecast_start_date, '%Y-%m-%d')
        end_date = datetime.strptime(site_forecast_end_date, '%Y-%m-%d')

        # 生成需要查询的月份列表
        current_month = start_date.replace(day=1)
        months_to_query = []
        while current_month <= end_date:
            months_to_query.append(current_month.strftime('%Y-%m'))
            # 移到下个月
            if current_month.month == 12:
                current_month = current_month.replace(year=current_month.year + 1, month=1)
            else:
                current_month = current_month.replace(month=current_month.month + 1)

        # 构建月份查询条件
        month_conditions = " OR ".join([f"forecast_month = '{month}'" for month in months_to_query])

        df = spark.sql(f"""
        WITH
        	site_pred_data AS
        	(
        		SELECT
        			forecast_date,
        			site_name,
        			forecast_package_volume,
        			real_package_volume,
        			version_name
        		FROM
        			(
        				SELECT
        					forecast_date,
        					site_name,
        					forecast_package_volume,
        					real_package_volume,
        					version_name,
        					ROW_NUMBER() OVER(PARTITION BY forecast_date, site_name ORDER BY version_name DESC) AS rn -- 多版本数据选择准确率最高的
        				FROM
        					app.app_order_ms_site_forecast_opsai_evaluation_det_d
        				WHERE
        					({month_conditions})
        					AND version_type = 'release'
        					AND site_name IS NOT NULL
        			)
        		WHERE
        			rn = 1
        	)
        	,
        	-- B网场地预测数据
        	site_forecast_data AS
        	(
        		SELECT
        			plan_date,
        			site_name,
        			weight_count,
        			real_count,
        			version_name
        		FROM
        			(
        				SELECT
        					plan_date,
        					site_name,
        					weight_count,
        					real_count,
        					version_name,
        					ROW_NUMBER() OVER(PARTITION BY plan_date, site_name ORDER BY version_name DESC) AS rn -- 多版本数据选择准确率最高的
        				FROM
        					app.app_dis_jdl_transport_kuaiyun_online_detail_ms_det_d
        				WHERE
        					({month_conditions})
        					AND version_type = 'release'
        					AND site_name IS NOT NULL
        			)
        		WHERE
        			rn = 1
        	)
        	,
        	combined_data AS
        	(
        		SELECT
        			forecast_date AS DATE,
        			site_name,
        			forecast_package_volume AS forecast_value,
        			real_package_volume AS real_value,
        			version_name AS version,
        			'site_pred_data' AS source
        		FROM
        			site_pred_data

        		UNION ALL

        		SELECT
        			plan_date AS DATE,
        			site_name,
        			weight_count AS forecast_value,
        			real_count AS real_value,
        			version_name AS version,
        			'site_forecast_data' AS source
        		FROM
        			site_forecast_data
        		WHERE
        			NOT EXISTS
        			(
        				SELECT
        					1
        				FROM
        					site_pred_data
        				WHERE
        					site_pred_data.forecast_date = site_forecast_data.plan_date
        					AND site_pred_data.site_name = site_forecast_data.site_name
        			)
        	)
        SELECT
        	DATE,
        	site_name,
        	forecast_value,
        	real_value,
        	version,
        	source
        FROM
        	combined_data
        WHERE
        	DATE BETWEEN '{site_forecast_start_date}' AND '{site_forecast_end_date}'
        ORDER BY
        	DATE,
        	site_name
            """)
        pandas_df = df.toPandas()
        return pandas_df
    except Exception as e:
        print(f"Error loading site forecast data: {str(e)}")
        # 如果查询失败，返回空的DataFrame以保证程序继续运行
        if "FileNotFoundException" in str(e) or "does not exist" in str(e):
            print("警告: 部分分区文件不存在，返回空的site预测数据以继续程序执行")
            import pandas as pd
            return pd.DataFrame(columns=['DATE', 'site_name', 'forecast_value', 'real_value', 'version', 'source'])
        else:
            raise


def initial_line_site_data(spark, line_start_date, line_end_date):
    """线路与场地的匹配数据"""
    try:
        df = spark.sql(f"""
            SELECT
                line_code,
                start_node_name
            FROM
                (
                    SELECT
                        line_code,
                        start_node_name,
                        ROW_NUMBER() OVER(PARTITION BY line_code ORDER BY start_node_code, end_node_code, start_node_name, end_node_name, depart_time DESC) AS rn
                    FROM
                        fdm.fdm_vrsbasic_line_resource_chain
                    WHERE
                        dp = 'ACTIVE'
                        AND yn = 1
                        AND line_type IN('1', '2', '40')
                        AND line_code NOT LIKE 'P%'
                        AND belong_network_type IN('B', 'C', 'B,C')
                        AND (
                            (SUBSTR(enable_time, 1, 10) <= '{line_start_date}' AND SUBSTR(disable_time, 1, 10) >= '{line_start_date}')
                            OR (SUBSTR(enable_time, 1, 10) <= '{line_end_date}' AND SUBSTR(disable_time, 1, 10) >= '{line_end_date}')
                            OR (SUBSTR(enable_time, 1, 10) >= '{line_start_date}' AND SUBSTR(disable_time, 1, 10) <= '{line_end_date}')
                        )
                )
            WHERE
                rn = 1
        """)
        pandas_df = df.toPandas()
        return pandas_df
    except Exception as e:
        print(f"Error loading data: {str(e)}")
        raise


def execute_in_thread(result_queue, func_name, func, *args, **kwargs):
    """线程执行函数，将结果放入队列"""
    try:
        result = func(*args, **kwargs)
        result_queue.put((func_name, result, None))
    except Exception as e:
        result_queue.put((func_name, None, str(e)))


def load_and_save_data_parallel(spark, past_params, real_params, site_params, line_params):
    """并行执行多个查询并分别保存结果"""
    result_queue = queue.Queue()
    past_func = partial(initial_past_book_data, spark, *past_params)
    real_func = partial(initial_real_time_book_data, spark, *real_params)
    site_func = partial(initial_site_forecast_data, spark, *site_params)
    line_func = partial(initial_line_site_data, spark, *line_params)
    threads = [
        threading.Thread(target=execute_in_thread,
                         args=(result_queue, "past", past_func)),
        threading.Thread(target=execute_in_thread,
                         args=(result_queue, "real", real_func)),
        threading.Thread(target=execute_in_thread,
                         args=(result_queue, "site", site_func)),
        threading.Thread(target=execute_in_thread,
                         args=(result_queue, "line", line_func))
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    past_df = None
    real_df = None
    site_df = None
    line_df = None
    errors = []

    for _ in range(4):
        func_name, result, error = result_queue.get()
        if error:
            errors.append(f"{func_name} 查询错误: {error}")
            print(f"数据加载错误 - {func_name}: {error}")
        elif func_name == "past":
            past_df = result
        elif func_name == "real":
            real_df = result
        elif func_name == "site":
            site_df = result
        else:
            line_df = result

    # 如果有错误，检查是否为关键数据加载失败
    if errors:
        critical_errors = []
        site_errors = []

        for error in errors:
            if "site 查询错误" in error:
                site_errors.append(error)
                print(f"非关键错误: {error}")
                # 为site_df提供空的DataFrame
                if site_df is None:
                    site_df = pd.DataFrame(
                        columns=['DATE', 'site_name', 'forecast_value', 'real_value', 'version', 'source'])
            else:
                critical_errors.append(error)

        # 只有关键数据加载失败时才抛出异常
        if critical_errors:
            error_message = "; ".join(critical_errors)
            raise RuntimeError(f"关键数据加载失败: {error_message}")

        if site_errors:
            print("警告: site预测数据加载失败，使用空数据继续执行")

    return past_df, real_df, site_df, line_df


# part2: 数据处理部分（简化版）
def concat_past_real_line(past_df, real_df, line_df, site_df=None):
    """拼接历史数据和实时数据"""
    # 重命名列以统一格式
    past_df = past_df[
        ['line_code', 'line_date', 'depart_time', 'line_type', 'business_type', 'volume_detail',
         'linked_volume_detail']]

    real_df = real_df.rename(
        columns={'route_line_code': 'line_code', 'depart_dt': 'line_date', 'trans_type': 'line_type'})[
        ['line_code', 'line_date', 'depart_time', 'line_type', 'business_type', 'volume_detail',
         'linked_volume_detail']]

    # 业务类型映射
    replace_map = {'11': 'B', '14': 'C'}
    real_df['business_type'] = real_df['business_type'].replace(replace_map)

    # 合并数据
    combined_df = pd.concat([past_df, real_df], ignore_index=True).sort_values(['line_code', 'line_date']).reset_index(
        drop=True)

    # 合并线路场地信息
    merged_df = pd.merge(
        combined_df,
        line_df[['line_code', 'start_node_name']],
        on='line_code',
        how='left'
    ).rename(columns={'start_node_name': 'site_name'})

    # 如果有site_df，合并场地预报数据
    if site_df is not None and not site_df.empty:
        print("=== 合并场地预报数据 ===")

        # 准备site_df用于合并 - 按日期和场地名称聚合
        site_daily = site_df.groupby(['DATE', 'site_name']).agg({
            'forecast_value': 'mean',
            'real_value': 'mean'
        }).reset_index()

        # 将line_date转换为datetime格式以匹配site_df的DATE格式
        merged_df['line_date'] = pd.to_datetime(merged_df['line_date'])
        site_daily['DATE'] = pd.to_datetime(site_daily['DATE'])

        # 合并场地预报数据
        merged_df = pd.merge(
            merged_df,
            site_daily[['DATE', 'site_name', 'forecast_value', 'real_value']],
            left_on=['line_date', 'site_name'],
            right_on=['DATE', 'site_name'],
            how='left'
        )

        # 删除重复的DATE列（如果存在）
        if 'DATE' in merged_df.columns and 'line_date' in merged_df.columns:
            merged_df = merged_df.drop(columns=['DATE'])

        print(f"合并场地预报数据完成，新增 {merged_df['forecast_value'].notna().sum()} 条预报记录")

    return merged_df


def fill_date_range(df, start_date, end_date):
    """填充日期范围，确保每条线路都有完整的日期范围数据

    Args:
        df: 输入数据框
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        填充后的数据框
    """
    print("=== 填充日期范围 ===")

    # 确保line_date是datetime格式
    df['line_date'] = pd.to_datetime(df['line_date'])

    # 获取当前时间（时分秒）
    current_time = pd.Timestamp.now().time()
    print(f"当前时间: {current_time}")

    # 获取所有唯一的线路代码
    line_codes = df['line_code'].unique()

    # 为每条线路创建单独的日期范围
    complete_dfs = []

    for line_code in line_codes:
        # 获取该线路的depart_time
        line_data = df[df['line_code'] == line_code]
        depart_time = None

        if len(line_data) > 0 and 'depart_time' in line_data.columns:
            # 获取该线路的depart_time（取第一条有效记录）
            depart_time_str = line_data['depart_time'].iloc[0]
            if pd.notna(depart_time_str):
                try:
                    # 解析depart_time为time对象
                    if isinstance(depart_time_str, str):
                        depart_time = pd.to_datetime(depart_time_str).time()
                    else:
                        depart_time = depart_time_str
                except:
                    pass

        # 根据当前时间与depart_time的关系确定日期范围
        end_date_dt = pd.to_datetime(end_date)
        if depart_time and current_time > depart_time:
            # 当前时间大于depart_time，使用end_date到end_date-13天
            start_range = end_date_dt - pd.Timedelta(days=13)
            end_range = end_date_dt
            print(
                f"线路 {line_code}: 当前时间({current_time}) > 发车时间({depart_time})，日期范围: {start_range.date()} 到 {end_range.date()}")
        else:
            # 当前时间小于等于depart_time，使用end_date-1天到end_date-14天
            start_range = end_date_dt - pd.Timedelta(days=14)
            end_range = end_date_dt - pd.Timedelta(days=1)
            if depart_time:
                print(
                    f"线路 {line_code}: 当前时间({current_time}) <= 发车时间({depart_time})，日期范围: {start_range.date()} 到 {end_range.date()}")
            else:
                print(f"线路 {line_code}: 无有效发车时间，使用默认日期范围: {start_range.date()} 到 {end_range.date()}")

        # 创建该线路的日期范围
        date_range = pd.date_range(start=start_range, end=end_range, freq='D')

        # 创建该线路的完整数据
        line_complete = pd.DataFrame({
            'line_code': line_code,
            'line_date': date_range
        })

        complete_dfs.append(line_complete)

    # 合并所有线路的完整数据
    complete_df = pd.concat(complete_dfs, ignore_index=True)

    # 将原始数据与完整数据合并
    df_merged = pd.merge(complete_df, df, on=['line_code', 'line_date'], how='left')

    # 填充其他列的默认值
    # 对于分类变量，使用前向填充和后向填充
    categorical_cols = ['depart_time', 'line_type', 'business_type', 'start_node_code', 'end_node_code', 'site_name']
    for col in categorical_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged.groupby('line_code')[col].fillna(method='ffill').fillna(method='bfill')

    # 对于数值变量，填充为0
    numeric_cols = ['volume_detail', 'linked_volume_detail', 'forecast_value', 'real_value']
    for col in numeric_cols:
        if col in df_merged.columns:
            df_merged[col] = df_merged[col].fillna(0)

    # 确保line_date列正确
    df_merged['line_date'] = pd.to_datetime(df_merged['line_date'])

    print(f"日期范围填充完成，填充前: {len(df)} 行，填充后: {len(df_merged)} 行")
    return df_merged


def handle_outliers(df):
    """处理异常值

    规则：
    1. 如果volume_detail为空或者负数，就把数据行中volume_detail、linked_volume_detail、forecast_value赋值0
    2. 如果volume_detail有值，那么如果linked_volume_detail、forecast_value有空值或负数，就用同line_code的取的这14天的数据对应列的均值来填充
    """
    print("=== 处理异常值 ===")

    # 确保line_date是datetime格式
    df['line_date'] = pd.to_datetime(df['line_date'])

    # 规则1: 如果volume_detail为空或者负数，就把数据行中volume_detail、linked_volume_detail、forecast_value赋值0
    mask_negative_volume = (df['volume_detail'].isna()) | (df['volume_detail'] < 0)
    df.loc[mask_negative_volume, ['volume_detail', 'linked_volume_detail', 'forecast_value']] = 0

    # 规则2: 如果volume_detail有值，那么如果linked_volume_detail、forecast_value有空值或负数，就用同line_code的取的这14天的数据对应列的均值来填充
    # 首先计算每个线路在过去14天内的均值
    df_sorted = df.sort_values(['line_code', 'line_date'])

    # 为每个线路计算滚动14天的均值
    window_size = 14
    for col in ['linked_volume_detail', 'forecast_value']:
        if col in df.columns:
            # 计算滚动均值
            df[f'{col}_rolling_mean'] = df_sorted.groupby('line_code')[col].transform(
                lambda x: x.rolling(window=window_size, min_periods=1).mean()
            )

            # 找到需要填充的位置：volume_detail有值，但col为空或负数
            mask_fill = (
                    (df['volume_detail'] > 0) &  # volume_detail有值且为正数
                    ((df[col].isna()) | (df[col] < 0))  # col为空或负数
            )

            # 用滚动均值填充
            df.loc[mask_fill, col] = df.loc[mask_fill, f'{col}_rolling_mean']

            # 删除临时列
            df = df.drop(columns=[f'{col}_rolling_mean'])

    print(f"异常值处理完成")
    return df


def add_date_features(df):
    """添加日期特征"""
    print("=== 添加日期特征 ===")

    # 确保line_date是datetime格式
    df['line_date'] = pd.to_datetime(df['line_date'])

    # 添加日期特征
    df['month'] = df['line_date'].dt.month / 12 - 0.5
    df['day'] = df['line_date'].dt.day / 31 - 0.5
    df['dayofweek'] = df['line_date'].dt.dayofweek / 6 - 0.5
    df['quarter'] = df['line_date'].dt.quarter / 4 - 0.5
    df['is_weekend'] = (df['line_date'].dt.dayofweek.isin([5, 6])).astype(int) - 0.5

    print(f"日期特征添加完成，新增5个特征字段")
    return df


# 已删除冗余的空值处理函数，使用更完善的日期范围填充和异常值处理函数


def main():
    """主函数 - 数据处理流程（极简版）"""
    print("=== PIR数据处理器 (极简版) ===")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 设置Spark环境
    os.environ["SPARK_SERVICE_IP_SUPPORT"] = 'true'
    os.environ["SETUPTOOLS_USE_DISTUTILS"] = "stdlib"

    # 创建Spark会话
    spark = SparkSession.builder \
        .appName("pir_data_simple") \
        .config("spark.executor.instances", "10") \
        .config("spark.executor.memory", "20g") \
        .config("spark.executor.cores", "10") \
        .config("spark.driver.memory", "4g") \
        .enableHiveSupport() \
        .getOrCreate()

    try:
        # 参数解析
        parser = argparse.ArgumentParser(description='PIR数据处理器（极简版）')
        parser.add_argument("--datadt", type=str,
                            default=(datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
                            help="数据日期，格式: YYYY-MM-DD")
        parser.add_argument("--output_dir", type=str,
                            default="/media/cfs/luohao163/test_aiflow2/PIR/dataset/line_seqdata/",
                            help="输出目录")

        args = parser.parse_args()

        # 解析日期参数
        data_dt = datetime.strptime(args.datadt, '%Y-%m-%d')

        # 计算各个时间段
        past_start_date = (data_dt - timedelta(days=13)).strftime('%Y-%m-%d')
        past_end_date = (data_dt - timedelta(days=1)).strftime('%Y-%m-%d')
        real_time_start_dt = (data_dt - timedelta(days=1)).strftime('%Y-%m-%d')
        real_time_start_depart = data_dt.strftime('%Y-%m-%d')
        real_time_end_depart = (data_dt + timedelta(days=1)).strftime('%Y-%m-%d')
        site_forecast_start_date = (data_dt - timedelta(days=13)).strftime('%Y-%m-%d')
        site_forecast_end_date = (data_dt + timedelta(days=2)).strftime('%Y-%m-%d')
        line_start_date = (data_dt - timedelta(days=13)).strftime('%Y-%m-%d')
        line_end_date = (data_dt + timedelta(days=2)).strftime('%Y-%m-%d')

        print(f"数据日期: {args.datadt}")
        print(f"历史数据范围: {past_start_date} 到 {past_end_date}")
        print(f"实时数据范围: {real_time_start_depart} 到 {real_time_end_depart}")

        # 1. 加载基础数据
        print("=== 开始加载基础数据 ===")
        past_df, real_df, site_df, line_df = load_and_save_data_parallel(
            spark,
            (past_start_date, past_end_date),
            (real_time_start_dt, real_time_start_depart, real_time_end_depart),
            (site_forecast_start_date, site_forecast_end_date),
            (line_start_date, line_end_date)
        )

        print("基础数据加载完成")

        # 2. 数据连接和处理
        print("=== 开始数据连接和处理 ===")
        combined_df = concat_past_real_line(past_df, real_df, line_df, site_df)
        print(f"合并数据形状: {combined_df.shape}")

        # 3. 日期范围填充
        print("=== 日期范围填充 ===")
        combined_df = fill_date_range(combined_df, past_start_date, real_time_end_depart)
        print(f"日期范围填充后数据形状: {combined_df.shape}")

        # 4. 异常值处理
        print("=== 异常值处理 ===")
        combined_df = handle_outliers(combined_df)
        print(f"异常值处理后数据形状: {combined_df.shape}")

        # 5. 添加日期特征
        print("=== 添加日期特征 ===")
        combined_df = add_date_features(combined_df)
        print(f"添加日期特征后数据形状: {combined_df.shape}")

        # 6. 保存合并后的数据
        print("=== 保存合并后的数据 ===")
        os.makedirs(args.output_dir, exist_ok=True)
        output_file = os.path.join(args.output_dir, f"combined_data.csv")
        combined_df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"合并数据已保存: {output_file}")

        # 7. 输出统计信息
        print("\n=== 处理完成统计 ===")
        print(f"处理日期: {args.datadt}")
        print(f"合并数据行数: {len(combined_df)}")
        print(f"线路数量: {combined_df['line_code'].nunique()}")
        print(f"场地数量: {combined_df['site_name'].nunique() if 'site_name' in combined_df.columns else 0}")
        if 'forecast_value' in combined_df.columns:
            forecast_count = combined_df['forecast_value'].notna().sum()
            print(f"有预报值的记录数: {forecast_count}")
        print(f"特征数量: {len(combined_df.columns)}")
        print(f"输出文件: {output_file}")

        print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("数据处理完成！")

        # 8. 生成预测数据Y
        print("=== 生成预测数据Y ===")
  
        prediction_df = generate_prediction_data_y(output_file)
        print("预测数据Y生成完成！")
        
    except Exception as e:
        print(f"数据处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        # 关闭Spark会话
        spark.stop()

    return 0


def generate_prediction_data_y(combined_data_path, output_path=None):
    """根据combined_data.csv生成预测数据Y
    
    Args:
        combined_data_path: combined_data.csv文件路径
        output_path: 输出文件路径，如果为None则使用默认路径
    
    Returns:
        生成的预测数据DataFrame
    """
    print("=== 生成预测数据Y ===")
    
    # 读取combined_data.csv
    df = pd.read_csv(combined_data_path)
    
    # 确保line_date是datetime格式
    df['line_date'] = pd.to_datetime(df['line_date'])
    
    # 获取所有唯一的线路
    line_codes = df['line_code'].unique()
    
    # 为每个线路创建预测数据
    prediction_rows = []
    
    for line_code in line_codes:
        # 获取该线路的最后一条记录
        line_data = df[df['line_code'] == line_code].sort_values('line_date')
        last_record = line_data.iloc[-1]
        
        # 计算下一天的日期
        next_date = last_record['line_date'] + pd.Timedelta(days=1)
        
        # 创建新行数据
        new_row = {
            'line_code': line_code,
            'line_date': next_date.strftime('%Y-%m-%d'),
            'pre_date': next_date.strftime('%Y-%m-%d'),
            'depart_time': last_record['depart_time'],
            'volume_detail': 0.0,
            'linked_volume_detail': 0.0,
            'forecast_value': 0.0
        }
        
        # 添加其他必要的列，使用默认值或从最后一条记录复制
        for col in ['line_type', 'business_type', 'site_name', 'real_value']:
            if col in last_record:
                new_row[col] = last_record[col]
            else:
                new_row[col] = None
        
        prediction_rows.append(new_row)
    
    # 创建DataFrame
    prediction_df = pd.DataFrame(prediction_rows)
    
    # 确保line_date是datetime格式
    prediction_df['line_date'] = pd.to_datetime(prediction_df['line_date'])
    
    # 添加日期特征
    prediction_df = add_date_features(prediction_df)
    
    # 保存到文件
    if output_path is None:
        output_path = os.path.join(os.path.dirname(combined_data_path), "combine_data_y.csv")
    
    prediction_df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"预测数据Y已保存: {output_path}")
    print(f"生成了 {len(prediction_df)} 条预测数据Y")
    
    return prediction_df


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)