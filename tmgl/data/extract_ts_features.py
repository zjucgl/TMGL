import pickle
import json

import numpy as np
import pandas as pd
from tqdm import tqdm

def extract_ts_features(root_path, cohort_file="cohort_data.csv", pre_hours=24, post_hours=24):
    """
    利用 PyHealth 提取 MIMIC-IV 时序特征
    
    Args:
        root_path (str): MIMIC-IV 数据集根目录
        cohort_file (str): ICU 患者队列文件 (CSV)
        pre_hours (int): 入 ICU 前提取的小时数
        post_hours (int): 入 ICU 后提取的小时数
    
    Returns:
        dict: 包含 stay_id -> (ts_pre, ts_post) 的字典
    """
    
    print("正在初始化 PyHealth MIMIC4Dataset...")
    # 这里我们利用 PyHealth 的标准流程，但只提取我们需要的特征
    # 注意：为了节省时间，可以先只处理 dev 集或部分数据
    
    # 核心步骤：
    # 1. 加载 MIMIC-IV 数据 (Chartevents, Labevents)
    # 2. 筛选 cohort 中的患者
    # 3. 按 stay_id 切分时间窗口
    # 4. 重采样 (每小时) 并插补
    
    # 由于 PyHealth 需要完整的 MIMIC-IV 目录结构，这里假设用户已经准备好了
    # 如果没有，可以使用模拟数据或自行实现 SQL 查询逻辑
    
    # 模拟实现：直接从数据库读取 Chartevents/Labevents (更灵活)
    from tmgl.data.db import get_db_connection
    engine = get_db_connection()
    
    print(f"读取队列数据: {cohort_file}")
    cohort_df = pd.read_csv(cohort_file)
    
    # 提取 Chartevents (主要生命体征)
    # itemid 示例: 220045 (Heart Rate), 220181 (Mean BP), 220210 (Resp Rate), 220277 (SpO2), 223761 (Temp F)
    chartevents_items = [220045, 220181, 220210, 220277, 223761]
    
    # 提取 Labevents (主要化验指标)
    # itemid 示例: 50912 (Creatinine), 50971 (Potassium), 50983 (Sodium), 51221 (Hematocrit), 51222 (Hemoglobin), 51249 (MCHC), 51250 (MCV), 51265 (Platelet), 51279 (RBC), 51301 (WBC)
    labevents_items = [50912, 50971, 50983, 51221, 51222, 51249, 51250, 51265, 51279, 51301]
    
    all_items = chartevents_items + labevents_items
    chart_item_str = ",".join(map(str, chartevents_items))
    lab_item_str = ",".join(map(str, labevents_items))
    
    print("正在提取 Chartevents/Labevents 数据")
    
    # SQL 查询逻辑 (联合查询)
    # 注意：Labevents 在 hosp schema，Chartevents 在 icu schema
    # 且 Labevents 使用 hadm_id 关联，Chartevents 使用 stay_id 关联
    
    # 优化：分批查询
    ts_data = {}
    
    # 遍历每个 stay_id 进行查询 (或者分批查询多个 stay_id)
    # 这里为了演示，采用简单的分批逻辑
    
    unique_stays = cohort_df['stay_id'].unique()
    batch_size = 100
    
    # 只跑前 100 个 batch (共 10000 个 stay) 用于快速验证
    # 如果想跑全量，请去掉 [:100] 切片
    # 如果想跑得更快，可以改小 batch_size 或切片
    
    # for i in tqdm(range(0, len(unique_stays), batch_size)):
    for i in tqdm(range(0, len(unique_stays), batch_size)):
        batch_stays = unique_stays[i:i+batch_size]
        stays_str = ",".join(map(str, batch_stays))
        
        # 查询 Chartevents
        chart_sql = f"""
        SELECT stay_id, charttime, itemid, valuenum
        FROM mimiciv_icu.chartevents
        WHERE stay_id IN ({stays_str})
          AND itemid IN ({chart_item_str})
          AND valuenum IS NOT NULL
        """
        
        # 查询 Labevents (需要通过 admissions 关联 stay_id，稍微复杂)
        # 这里简化：先查 hadm_id，再查 labevents
        batch_hadms = cohort_df[cohort_df['stay_id'].isin(batch_stays)]['hadm_id'].unique()
        hadms_str = ",".join(map(str, batch_hadms))
        
        if not hadms_str:
            continue
            
        lab_sql = f"""
        SELECT hadm_id, charttime, itemid, valuenum
        FROM mimiciv_hosp.labevents
        WHERE hadm_id IN ({hadms_str})
          AND itemid IN ({lab_item_str})
          AND valuenum IS NOT NULL
        """
        
        chart_df = pd.read_sql(chart_sql, engine)
        lab_df = pd.read_sql(lab_sql, engine)
        
        stay_hadm_map = cohort_df[
            cohort_df['stay_id'].isin(batch_stays)
        ][['stay_id', 'hadm_id', 'icu_intime', 'icu_outtime']].drop_duplicates()
        stay_hadm_map['icu_intime'] = pd.to_datetime(stay_hadm_map['icu_intime'])
        stay_hadm_map['icu_outtime'] = pd.to_datetime(stay_hadm_map['icu_outtime'])

        if not lab_df.empty:
            lab_df = lab_df.reset_index(drop=True).reset_index(names='lab_event_id')
            lab_df['charttime'] = pd.to_datetime(lab_df['charttime'])

            lab_merged = pd.merge(lab_df, stay_hadm_map, on='hadm_id', how='inner')
            lab_merged['relative_hours'] = (
                lab_merged['charttime'] - lab_merged['icu_intime']
            ).dt.total_seconds() / 3600.0

            candidate_labs = lab_merged[
                (lab_merged['relative_hours'] >= -pre_hours)
                & (lab_merged['relative_hours'] <= post_hours)
            ].copy()

            if not candidate_labs.empty:
                candidate_labs['abs_relative_hours'] = candidate_labs['relative_hours'].abs()
                candidate_labs = candidate_labs.sort_values(
                    ['lab_event_id', 'abs_relative_hours', 'icu_intime']
                )
                lab_assigned = candidate_labs.drop_duplicates('lab_event_id', keep='first')
                lab_assigned = lab_assigned[['stay_id', 'charttime', 'itemid', 'valuenum']]
            else:
                lab_assigned = pd.DataFrame(columns=['stay_id', 'charttime', 'itemid', 'valuenum'])
        else:
            lab_assigned = pd.DataFrame(columns=['stay_id', 'charttime', 'itemid', 'valuenum'])
        
        # 合并数据
        combined = pd.concat([
            chart_df[['stay_id', 'charttime', 'itemid', 'valuenum']],
            lab_assigned[['stay_id', 'charttime', 'itemid', 'valuenum']]
        ])
        
        # 转换时间
        combined['charttime'] = pd.to_datetime(combined['charttime'])
        
        # 对每个 stay 进行处理
        for stay_id in batch_stays:
            stay_data = combined[combined['stay_id'] == stay_id].copy()
            if stay_data.empty:
                continue
                
            # 获取 ICU 入科时间
            icu_intime = pd.to_datetime(stay_hadm_map[stay_hadm_map['stay_id'] == stay_id]['icu_intime'].iloc[0])
            
            # 计算相对时间 (小时)
            stay_data['relative_hours'] = (stay_data['charttime'] - icu_intime).dt.total_seconds() / 3600.0
            
            # 筛选时间窗口 [-pre_hours, +post_hours]
            mask = (stay_data['relative_hours'] >= -pre_hours) & (stay_data['relative_hours'] <= post_hours)
            valid_data = stay_data[mask].copy()
            
            if valid_data.empty:
                continue
                
            # 重采样 (每小时) 并插补
            # 构建时间索引: [-pre, -pre+1, ..., 0, ..., post]
            # 特征维度: len(all_items)
            
            # Pivot table: Index=relative_hour (rounded), Columns=itemid, Values=mean(valuenum)
            valid_data['hour_idx'] = valid_data['relative_hours'].apply(np.floor).astype(int)
            
            pivot = valid_data.pivot_table(index='hour_idx', columns='itemid', values='valuenum', aggfunc='mean')
            
            # 重建完整索引
            full_idx = range(-pre_hours, post_hours + 1)
            pivot = pivot.reindex(full_idx)
            
            # 缺失值插补 (Forward Fill -> Backward Fill -> 0)
            pivot = pivot.ffill().bfill().fillna(0)
            
            # 确保列完整
            for item in all_items:
                if item not in pivot.columns:
                    pivot[item] = 0.0
            
            # 按预定义 item 顺序对齐，避免不同运行时的列顺序漂移
            pivot = pivot[all_items]
            
            # 切分 Pre/Post
            # Pre: [-pre_hours, 0)
            # Post: [0, post_hours]
            
            ts_pre = pivot.loc[-pre_hours:-1].values # Shape: (pre_hours, num_features)
            ts_post = pivot.loc[0:post_hours-1].values # Shape: (post_hours, num_features)
            
            # 确保形状正确 (处理边界情况)
            if ts_pre.shape[0] < pre_hours:
                # Pad with zeros
                pad = np.zeros((pre_hours - ts_pre.shape[0], len(all_items)))
                ts_pre = np.vstack([pad, ts_pre])
                
            if ts_post.shape[0] < post_hours:
                pad = np.zeros((post_hours - ts_post.shape[0], len(all_items)))
                ts_post = np.vstack([ts_post, pad])
            
            ts_data[stay_id] = {
                'ts_pre': ts_pre,
                'ts_post': ts_post
            }
            
    print(f"时序特征提取完成！共 {len(ts_data)} 个 stay 有数据。")
    
    # 保存为 Pickle
    with open("ts_features.pkl", "wb") as f:
        pickle.dump(ts_data, f)

    with open("ts_feature_spec.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "anchor_event": "icu_intime",
                "pre_hours": pre_hours,
                "post_hours": post_hours,
                "chartevents_itemids": chartevents_items,
                "labevents_itemids": labevents_items,
                "feature_order": all_items,
                "num_stays_with_ts": len(ts_data),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        
    return ts_data

if __name__ == "__main__":
    extract_ts_features(".")
