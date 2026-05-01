import pandas as pd

# 读取预处理后的CSV
df_train = pd.read_csv("../data/processed/train.csv", encoding="utf-8-sig")
df_val = pd.read_csv("../data/processed/val.csv", encoding="utf-8-sig")
df_test = pd.read_csv("../data/processed/test.csv", encoding="utf-8-sig")

# 调整筛选规则：中文短文本≥10字 且 ≤150字（适配cnews数据集）
def filter_and_truncate_short_text(df):
    df["text_length"] = df["text"].str.len()
    # 对>150字的文本，截断到前150字；<10字的删除
    df["text"] = df.apply(lambda x: x["text"][:150] if x["text_length"] > 150 else x["text"], axis=1)
    df_filtered = df[(df["text_length"] >= 10)].reset_index(drop=True)
    df_filtered = df_filtered.drop("text_length", axis=1)
    return df_filtered

# 筛选三个数据集
df_train_short = filter_and_truncate_short_text(df_train)
df_val_short = filter_and_truncate_short_text(df_val)
df_test_short = filter_and_truncate_short_text(df_test)

# 查看筛选结果
print(f"训练集筛选后：{len(df_train_short)}条（原{len(df_train)}条）")
print(f"验证集筛选后：{len(df_val_short)}条（原{len(df_val)}条）")
print(f"测试集筛选后：{len(df_test_short)}条（原{len(df_test)}条）")

# 保存筛选后的短文本数据集
df_train_short.to_csv("../data/processed/train_short.csv", index=False, encoding="utf-8-sig")
df_val_short.to_csv("../data/processed/val_short.csv", index=False, encoding="utf-8-sig")
df_test_short.to_csv("../data/processed/test_short.csv", index=False, encoding="utf-8-sig")
print("✅ 短文本筛选完成，保存到data/processed文件夹")