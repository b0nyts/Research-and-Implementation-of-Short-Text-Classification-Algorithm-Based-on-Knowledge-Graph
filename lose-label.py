import pandas as pd

# 加载三元组文件
triples_df = pd.read_csv("C:/Users/86151/Desktop/KG_ShortText_Classify/kg/triples/kg_triples.csv", encoding="utf-8-sig")

# 提取所有已覆盖的标签（所属类别维度）
covered_labels = set(triples_df[triples_df["relation"] == "所属类别"]["tail_entity"].tolist())

# 加载完整标签列表（从config_new.py复制LABEL_LIST）
LABEL_LIST = [
    "health", "joke", "digi", "constellation", "movie", "star", "science", "photo",
    "pet", "music", "sex", "design", "baby", "education", "drama", "it", "comic",
    "manage", "money", "lottery", "sports", "beauty", "game", "news", "house",
    "dress", "travel", "mass_communication", "food", "car", "tv", "cultural"# 请替换为你的完整32类
]

# 找出缺失的标签
missing_labels = [label for label in LABEL_LIST if label not in covered_labels]
print(f"缺失的标签：{missing_labels}")