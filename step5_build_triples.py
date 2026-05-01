# -*- coding: utf-8 -*-
import os
import pandas as pd
import jieba
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module='jieba')
import sys

sys.path.append(os.path.dirname(__file__))
from collections import Counter, defaultdict

# ===================== 配置项 =====================
CSV_OUTPUT_PATH = "C:/Users/86151/Desktop/KG_ShortText_Classify - fix/data/processed/train_final.csv"  # 训练集路径
KG_ENTITY_PATH = "C:/Users/86151/Desktop/KG_ShortText_Classify - fix/kg/triples/kg_entities.csv"  # step4自动挖掘的实体路径
KG_TRIPLES_PATH = os.path.join(os.path.dirname(__file__), "kg/triples/kg_triples.csv")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LABEL_LIST = [
    "health", "movie", "travel", "sports", "baby", "star", "news",
    "constellation", "game", "digi", "car", "food", "house", "it",
    "joke", "beauty", "money", "education", "pet", "music", "dress",
    "science", "lottery", "cultural", "comic", "manage", "design",
    "sex", "mass_communication", "photo", "drama", "tv", "unknown"
]


# ===================== 核心函数 =====================
def load_data():
    """加载step4的实体+训练集+实体-标签映射"""
    # 1. 加载核心实体
    if not os.path.exists(KG_ENTITY_PATH):
        print(f"❌ 未找到核心实体文件：{KG_ENTITY_PATH}")
        sys.exit(1)
    entities_df = pd.read_csv(KG_ENTITY_PATH, encoding="utf-8-sig")
    core_entities = set(entities_df["entity"].tolist())
    print(f"✅ 加载核心实体完成，共{len(core_entities)}个")

    # 2. 加载训练集
    if not os.path.exists(CSV_OUTPUT_PATH):
        print(f"❌ 未找到训练集文件：{CSV_OUTPUT_PATH}")
        sys.exit(1)
    df_train = pd.read_csv(CSV_OUTPUT_PATH, encoding="utf-8-sig")
    print(f"✅ 加载训练集完成，共{len(df_train)}条数据")

    # 3. 加载实体-标签映射
    entity2label_path = os.path.join(BASE_DIR, "kg/triples/entity2label.csv")
    if not os.path.exists(entity2label_path):
        print(f"❌ 未找到实体-标签映射文件：{entity2label_path}")
        sys.exit(1)
    entity2label_df = pd.read_csv(entity2label_path, encoding="utf-8-sig")
    entity2label = dict(zip(entity2label_df["entity"], entity2label_df["label"]))
    print(f"✅ 加载实体-标签映射完成，共{len(entity2label)}个实体")

    return core_entities, df_train, entity2label


def calc_co_occur(core_entities, df_train, entity2label):
    """统计同标签实体的共现关系"""
    co_occur = defaultdict(Counter)
    stop_words = {'的', '了', '是', '我', '你', '他', '这', '那', '就', '都'}

    for _, row in df_train.iterrows():
        text = row["text"]
        label = row["label"]
        if pd.isna(text) or label not in LABEL_LIST:
            continue
        # 分词+筛选核心实体
        words = jieba.lcut(text.strip())
        words = [w for w in words if w in core_entities and w not in stop_words]
        if len(words) < 2:
            continue
        # 统计两两共现
        words = list(set(words))  # 去重
        for i in range(len(words)):
            for j in range(i + 1, len(words)):
                e1, e2 = words[i], words[j]
                # 确保两个实体都属于当前标签
                if entity2label.get(e1) == label and entity2label.get(e2) == label:
                    co_occur[label][(e1, e2)] += 1
                    co_occur[label][(e2, e1)] += 1
    print(f"✅ 统计共现完成，覆盖{len(co_occur)}个标签")
    return co_occur


def build_triples(core_entities, entity2label, co_occur):
    """构建三元组：所属类别 + 关联实体"""
    triples = []
    # 1. 所属类别三元组
    for entity, label in entity2label.items():
        triples.append([entity, "所属类别", label])
    # 2. 关联实体三元组（共现≥5次）
    processed = set()
    for label, counter in co_occur.items():
        for (e1, e2), count in counter.items():
            if count >= 5 and (e1, e2) not in processed:
                triples.append([e1, "关联实体", e2])
                processed.add((e1, e2))
                processed.add((e2, e1))
    # 去重
    triples_df = pd.DataFrame(triples, columns=["head_entity", "relation", "tail_entity"])
    triples_df = triples_df.drop_duplicates(keep="first").reset_index(drop=True)
    print(
        f"✅ 构建三元组完成，共{len(triples_df)}条（所属类别：{len(entity2label)}条，关联实体：{len(triples_df) - len(entity2label)}条）")
    # 统计标签覆盖数
    covered_labels = set(triples_df[triples_df["relation"] == "所属类别"]["tail_entity"].tolist())
    print(f"✅ 标签覆盖数：{len(covered_labels)}/{len(LABEL_LIST)}")
    return triples_df


def save_triples(triples_df):
    """保存三元组"""
    os.makedirs(os.path.dirname(KG_TRIPLES_PATH), exist_ok=True)
    triples_df.to_csv(KG_TRIPLES_PATH, index=False, encoding="utf-8-sig")
    print(f"✅ 三元组保存完成，路径：{KG_TRIPLES_PATH}")


# ===================== 主函数 =====================
if __name__ == "__main__":
    core_entities, df_train, entity2label = load_data()
    co_occur = calc_co_occur(core_entities, df_train, entity2label)
    triples_df = build_triples(core_entities, entity2label, co_occur)
    save_triples(triples_df)
    # 打印示例
    print("\n🔍 三元组示例：")
    print(triples_df.head(10))