import pandas as pd
import re
from tmgl.data.db import get_db_connection

def clean_text(text):
    """清洗 Radiology 报告文本"""
    if pd.isna(text):
        return ""
    
    # 提取 IMPRESSION 部分 (如果存在)
    impression_match = re.search(r"IMPRESSION:(.*)", text, re.DOTALL | re.IGNORECASE)
    if impression_match:
        text = impression_match.group(1)
    
    # 剔除脱敏信息 (___)
    text = re.sub(r"___", "", text)
    
    # 去除多余空格和换行符
    text = re.sub(r"\s+", " ", text).strip()
    
    return text

def extract_text_features(cohort_file="cohort_data.csv", pre_days=3, post_days=3):
    print("正在连接数据库...")
    engine = get_db_connection()
    
    print(f"读取队列数据: {cohort_file}")
    cohort_df = pd.read_csv(cohort_file)
    
    # 提取 Radiology 报告
    sql_query = """
    SELECT 
        r.subject_id,
        r.hadm_id,
        r.note_id,
        r.charttime,
        r.note_type,
        r.text
    FROM mimiciv_note.radiology r
    WHERE r.hadm_id IN (SELECT hadm_id FROM mimiciv_icu.icustays)
    """
    
    print("正在提取 Radiology 报告 (可能需要较长时间)...")
    text_data = []
    
    chunk_size = 50000
    for chunk in pd.read_sql(sql_query, engine, chunksize=chunk_size):
        valid_hadms = set(cohort_df['hadm_id'].unique())
        chunk = chunk[chunk['hadm_id'].isin(valid_hadms)]
        
        if not chunk.empty:
            text_data.append(chunk)
            
    if not text_data:
        print("未找到匹配的 Radiology 报告。")
        return pd.DataFrame()

    all_text_df = pd.concat(text_data, ignore_index=True)
    
    print(f"共提取 {len(all_text_df)} 条 Radiology 报告。正在进行时间对齐...")
    
    # 合并 cohort 数据以获取 icu_intime
    # 注意：保留所有 Note 的详细信息，不再聚合
    merged_df = pd.merge(all_text_df, cohort_df[['hadm_id', 'stay_id', 'icu_intime']], on='hadm_id', how='inner')
    
    # 转换时间格式
    merged_df['note_time'] = pd.to_datetime(merged_df['charttime'])
    merged_df['icu_intime'] = pd.to_datetime(merged_df['icu_intime'])
    
    # 计算相对时间 (天)
    merged_df['days_from_icu_intime'] = (merged_df['note_time'] - merged_df['icu_intime']).dt.total_seconds() / 86400.0
    
    # 筛选时间窗口 [-pre_days, +post_days]
    mask = (merged_df['days_from_icu_intime'] >= -pre_days) & (merged_df['days_from_icu_intime'] <= post_days)
    filtered_df = merged_df[mask].copy()
    
    print("正在清洗文本...")
    filtered_df['cleaned_text'] = filtered_df['text'].apply(clean_text)
    
    # 重命名列以符合要求
    # 保留: stay_id, note_id, note_type, note_time, icu_intime, days_from_icu_intime, text
    final_columns = [
        'stay_id', 'subject_id', 'hadm_id', 'note_id', 
        'note_type', 'note_time', 'icu_intime', 'days_from_icu_intime', 
        'cleaned_text'
    ]
    
    final_text_features = filtered_df[final_columns].sort_values(['stay_id', 'note_time'])
    
    print(f"文本特征提取完成！共保留 {len(final_text_features)} 条 Note 记录。")
    final_text_features.to_csv("text_features.csv", index=False)
    
    return final_text_features

if __name__ == "__main__":
    extract_text_features()
