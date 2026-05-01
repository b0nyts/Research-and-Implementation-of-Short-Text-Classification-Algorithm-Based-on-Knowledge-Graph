import pandas as pd
import os

# -------------------------- 你需要修改的地方（仅改这3个路径） --------------------------
# 对接你的raw文件夹路径（按实际工程路径修改，相对路径更稳妥）
train_path = "../data/raw/train.txt"
val_path = "../data/raw/val.txt"
test_path = "../data/raw/test.txt"
# ----------------------------------------------------------------------

# 定义读取函数（不变，适配“标签\t文本”格式）
def read_cnews(file_path):
    labels = []
    texts = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            # 拆分标签和文本（按\t分割，避免文本含\t报错）
            if "\t" not in line:
                print(f"⚠️ 跳过格式错误行：{line}")
                continue
            label, text = line.split("\t", 1)
            labels.append(label)
            texts.append(text)
    return pd.DataFrame({"label": labels, "text": texts})

# 读取三个数据集
df_train = read_cnews(train_path)
df_val = read_cnews(val_path)
df_test = read_cnews(test_path)

# 查看基本信息（自动识别32类标签，无需手动配置）
print("训练集条数：", len(df_train))
print("验证集条数：", len(df_val))
print("测试集条数：", len(df_test))
print("分类标签（共{}类）：".format(len(df_train["label"].unique())), df_train["label"].unique())
print("文本长度示例：", df_train["text"].str.len().head())

# 保存为CSV（路径不变，覆盖原有cnews的CSV文件）
df_train.to_csv("../data/processed/train.csv", index=False, encoding="utf-8-sig")
df_val.to_csv("../data/processed/val.csv", index=False, encoding="utf-8-sig")
df_test.to_csv("../data/processed/test.csv", index=False, encoding="utf-8-sig")
print("✅ 数据集已转成CSV格式，保存到data/processed文件夹")