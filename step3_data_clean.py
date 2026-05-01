import pandas as pd

# 读取筛选后的短文本数据集
df_train = pd.read_csv("../data/processed/train_short.csv", encoding="utf-8-sig")
df_val = pd.read_csv("../data/processed/val_short.csv", encoding="utf-8-sig")
df_test = pd.read_csv("../data/processed/test_short.csv", encoding="utf-8-sig")

# 清洗函数：删除空值、重复数据
def clean_data(df):
    # 删除空值（文本或标签为空）
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
    # 删除重复文本
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return df

# 清洗三个数据集
df_train_clean = clean_data(df_train)
df_val_clean = clean_data(df_val)
df_test_clean = clean_data(df_test)

# 查看清洗结果
print(f"训练集清洗后：{len(df_train_clean)}条（原{len(df_train)}条）")
print(f"验证集清洗后：{len(df_val_clean)}条（原{len(df_val)}条）")
print(f"测试集清洗后：{len(df_test_clean)}条（原{len(df_test)}条）")

# 保存最终干净的数据集（后续所有操作都用这个）
df_train_clean.to_csv("../data/processed/train_final.csv", index=False, encoding="utf-8-sig")
df_val_clean.to_csv("../data/processed/val_final.csv", index=False, encoding="utf-8-sig")
df_test_clean.to_csv("../data/processed/test_final.csv", index=False, encoding="utf-8-sig")
print("✅ 数据清洗完成，最终数据集已保存！")