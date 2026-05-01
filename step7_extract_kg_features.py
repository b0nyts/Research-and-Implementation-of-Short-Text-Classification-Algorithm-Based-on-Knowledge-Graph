# -*- coding: utf-8 -*-
import os
import pickle
import pandas as pd
import numpy as np
from tqdm import tqdm

# =========================
# 0) 路径配置（只改这里即可）
# =========================
PROJECT_ROOT = r"D:\学校\小毕设\KG_ShortText_Classify - fix"

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
KG_DIR = os.path.join(PROJECT_ROOT, "kg", "triples")
FEATURE_DIR = os.path.join(PROJECT_ROOT, "kg", "features")

os.makedirs(FEATURE_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(DATA_DIR, "train_final.csv")
VAL_CSV   = os.path.join(DATA_DIR, "val_final.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test_final.csv")

# KG 文件
ENTITY2LABEL_CSV = os.path.join(KG_DIR, "entity2label.csv")

# 输出
TRAIN_PKL = os.path.join(FEATURE_DIR, "train_kg.pkl")
VAL_PKL   = os.path.join(FEATURE_DIR, "val_kg.pkl")
TEST_PKL  = os.path.join(FEATURE_DIR, "test_kg.pkl")

TEXT_COL = "text"
LABEL_COL = "label"


# =========================
# 1) 加载 KG 实体
# =========================
print("📦 Loading KG entities...")
ent_df = pd.read_csv(ENTITY2LABEL_CSV)

# entity2label.csv 至少要有一列叫 entity
assert "entity" in ent_df.columns, "entity2label.csv 必须包含 'entity' 列"

entities = ent_df["entity"].astype(str).tolist()
entity2id = {e: i for i, e in enumerate(entities)}

KG_DIM = len(entity2id)

print(f"✅ KG entity count: {KG_DIM}")
print(f"🔎 Sample entities: {entities[:10]}")


# =========================
# 2) KG 特征提取函数
# =========================
def extract_kg_feature(text: str) -> np.ndarray:
    """
    对一条文本生成 KG 特征向量（multi-hot）
    """
    vec = np.zeros(KG_DIM, dtype=np.float32)
    for ent, idx in entity2id.items():
        if ent in text:
            vec[idx] = 1.0
    return vec


def process_split(csv_path: str, save_path: str, name: str):
    df = pd.read_csv(csv_path)
    print(f"\n🔨 Processing {name}: {len(df)} samples")

    kg_features = []
    hit_count = 0

    for text in tqdm(df[TEXT_COL].astype(str), desc=f"{name} KG"):
        vec = extract_kg_feature(text)
        if vec.sum() > 0:
            hit_count += 1
        kg_features.append(vec)

    df["kg_feature"] = kg_features

    with open(save_path, "wb") as f:
        pickle.dump(df, f)

    print(f"✅ Saved {name} KG features → {save_path}")
    print(f"📊 Hit ratio ({name}): {hit_count / len(df):.4f}")


# =========================
# 3) 主流程
# =========================
if __name__ == "__main__":
    process_split(TRAIN_CSV, TRAIN_PKL, "train")
    process_split(VAL_CSV,   VAL_PKL,   "val")
    process_split(TEST_CSV,  TEST_PKL,  "test")

    print("\n🎉 Step7 finished successfully.")
