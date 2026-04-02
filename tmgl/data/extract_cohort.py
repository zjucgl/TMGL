import pandas as pd
from tmgl.data.db import get_db_connection

def extract_cohort():
    print("正在连接数据库...")
    engine = get_db_connection()
    
    # 提取 ICU 患者队列 (Cohort Extraction)
    # 筛选条件:
    # 1. 年龄 >= 18 (成年人)
    # 2. 必须有 ICU 入科记录 (mimiciv_icu.icustays)
    # 3. 提取 hospital_expire_flag 作为预测目标 (0: 存活, 1: 死亡)
    
    sql_query = """
    WITH cohort AS (
        SELECT 
            ie.subject_id,
            ie.hadm_id,
            ie.stay_id,
            ie.intime AS icu_intime,
            ie.outtime AS icu_outtime,
            p.gender,
            p.anchor_age,
            a.hospital_expire_flag,
            ie.los AS icu_los,
            EXTRACT(EPOCH FROM (a.dischtime - a.admittime)) / 86400.0 AS hosp_los_days
        FROM mimiciv_icu.icustays ie
        JOIN mimiciv_hosp.patients p ON ie.subject_id = p.subject_id
        JOIN mimiciv_hosp.admissions a ON ie.hadm_id = a.hadm_id
        WHERE p.anchor_age >= 18
    )
    SELECT * FROM cohort
    ORDER BY subject_id, icu_intime
    """
    
    print("正在提取 ICU 患者队列...")
    cohort_df = pd.read_sql(sql_query, engine)
    
    print(f"提取完成！共获取 {len(cohort_df)} 个 ICU stays。")
    print(cohort_df.head())
    
    # 保存为 CSV
    cohort_df.to_csv("cohort_data.csv", index=False)
    print("队列数据已保存至 cohort_data.csv")
    
    return cohort_df

if __name__ == "__main__":
    extract_cohort()
