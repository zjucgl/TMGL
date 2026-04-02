import pandas as pd
import pickle
import numpy as np
from tqdm import tqdm

def merge_data(cohort_file="cohort_data.csv", text_file="text_features.csv", ts_file="ts_features.pkl"):
    print("正在加载数据...")
    
    # 加载队列数据
    cohort_df = pd.read_csv(cohort_file)
    print(f"Cohort: {len(cohort_df)} stays")
    
    # 加载文本数据
    text_df = pd.read_csv(text_file)
    print(f"Text (Rows): {len(text_df)}")
    
    # 加载时序数据
    with open(ts_file, "rb") as f:
        ts_data = pickle.load(f)
    print(f"TS: {len(ts_data)} stays")
    
    # 合并
    # 核心逻辑：保留 text_df 的 Long Format 结构（或者根据 stay_id 聚合为 list of dict）
    # 这里我们采用 "List of Dict" 方式聚合文本，保留所有元数据
    
    print("正在合并双模态数据...")
    merged_data = []
    
    # 预处理文本数据：按 stay_id 分组
    text_grouped = text_df.groupby('stay_id')
    
    for _, row in tqdm(cohort_df.iterrows(), total=len(cohort_df)):
        stay_id = row['stay_id']
        label = row['hospital_expire_flag']
        
        # 1. 获取文本 (List of Dicts)
        # 结构: [{'text': '...', 'time': ..., 'days': ...}, ...]
        notes_pre = []
        notes_post = []
        
        if stay_id in text_grouped.groups:
            group = text_grouped.get_group(stay_id)
            
            for _, note_row in group.iterrows():
                note_item = {
                    'text': str(note_row['cleaned_text']),
                    'note_id': note_row['note_id'],
                    'note_type': note_row['note_type'],
                    'note_time': note_row['note_time'],
                    'icu_intime': note_row['icu_intime'],
                    'days_from_icu_intime': note_row['days_from_icu_intime']
                }
                
                if note_row['days_from_icu_intime'] < 0:
                    notes_pre.append(note_item)
                else:
                    notes_post.append(note_item)
            
        # 2. 获取时序
        if stay_id in ts_data:
            ts_pre = ts_data[stay_id]['ts_pre']
            ts_post = ts_data[stay_id]['ts_post']
        else:
            num_features = 15 
            ts_pre = np.zeros((24, num_features))
            ts_post = np.zeros((24, num_features))
            
        # 3. 构造样本
        sample = {
            'stay_id': stay_id,
            'subject_id': row['subject_id'],
            'hadm_id': row['hadm_id'],
            'label': label,
            'notes_pre': notes_pre,   # List of Dicts
            'notes_post': notes_post, # List of Dicts
            'ts_pre': ts_pre,
            'ts_post': ts_post,
            'static_features': {
                'age': row['anchor_age'],
                'gender': row['gender'],
                'los': row['icu_los']
            }
        }
        
        merged_data.append(sample)
        
    print(f"合并完成！共生成 {len(merged_data)} 个样本。")
    
    # 保存为最终 Pickle
    output_file = "multimodal_dataset.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(merged_data, f)
        
    print(f"最终数据集已保存至: {output_file}")
    print("数据结构示例 (Text 部分):")
    if merged_data[0]['notes_pre']:
        print(merged_data[0]['notes_pre'][0])
    else:
        print("No pre-ICU notes for first sample.")
    
    return merged_data

if __name__ == "__main__":
    merge_data()
