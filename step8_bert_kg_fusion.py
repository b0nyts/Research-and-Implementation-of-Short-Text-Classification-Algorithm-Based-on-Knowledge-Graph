# -*- coding: utf-8 -*-
import os
import time
import logging
from datetime import datetime
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from torch.optim import AdamW
from tqdm import tqdm

from sklearn.metrics import precision_recall_fscore_support

# =========================
# 0) 路径配置（只改这里即可）
# =========================
PROJECT_ROOT = r"D:\学校\小毕设\KG_ShortText_Classify - fix"
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
KG_FEATURE_DIR = os.path.join(PROJECT_ROOT, "kg", "features")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "bert_kg_fusion_best.pth")

TRAIN_PKL = os.path.join(KG_FEATURE_DIR, "train_kg.pkl")
VAL_PKL   = os.path.join(KG_FEATURE_DIR, "val_kg.pkl")
TEST_PKL  = os.path.join(KG_FEATURE_DIR, "test_kg.pkl")

TEXT_COL = "text"
LABEL_COL = "label"
KG_COL = "kg_feature"

# =========================
# 1) 模型与训练参数
# =========================
MODEL_NAME = "bert-base-chinese"
BATCH_SIZE = 32
EPOCHS = 5
LR = 2e-5
MAX_LEN = 80

KG_HIDDEN = 128
DROPOUT = 0.1

# Gate：是否增加“偏置让模型更倾向于关闭 KG”
# 经验：负数会更保守（更容易关掉 KG），通常能减少 KG 噪声影响
GATE_BIAS_INIT = -1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup_logger(tag: str) -> logging.Logger:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(LOG_DIR, f"{tag}_{ts}.log")

    logger = logging.getLogger(tag)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)

    logger.info(f"Log file: {log_path}")
    return logger


class KgFusionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label2id: dict, max_len: int):
        self.texts = df[TEXT_COL].astype(str).tolist()
        self.labels = df[LABEL_COL].astype(str).tolist()
        self.kg = df[KG_COL].tolist()  # 每行是 np.ndarray
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx: int):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        kg_vec = np.asarray(self.kg[idx], dtype=np.float32)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "kg_feature": torch.tensor(kg_vec, dtype=torch.float32),
            "label": torch.tensor(self.label2id[self.labels[idx]], dtype=torch.long),
        }


def build_label2id_from_df(train_df: pd.DataFrame) -> dict:
    labels = sorted(train_df[LABEL_COL].astype(str).unique().tolist())
    return {lab: i for i, lab in enumerate(labels)}


# =========================
# 2) 门控融合模型
# =========================
class BertKgGateFusionModel(nn.Module):
    """
    关键思想：
    - KG 不是对所有样本都可靠（尤其命中率低时）
    - 用 gate 学习“要不要用 KG、用多少 KG”
    """
    def __init__(self, model_name: str, num_classes: int, kg_dim: int, kg_hidden: int, dropout: float):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        bert_hidden = self.bert.config.hidden_size

        # KG 表示
        self.kg_mlp = nn.Sequential(
            nn.Linear(kg_dim, kg_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Gate：输入用 (text_vec + kg_vec) 生成一个向量门控（逐维门控）
        self.gate = nn.Linear(bert_hidden + kg_hidden, kg_hidden)

        # 初始化 gate bias，让模型一开始更倾向于“少用 KG”
        nn.init.constant_(self.gate.bias, GATE_BIAS_INIT)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(bert_hidden + kg_hidden, num_classes)
        )

    def forward(self, input_ids, attention_mask, kg_feature, return_gate_stats: bool = False):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # pooled: 优先 pooler_output；否则取 CLS
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            text_vec = out.pooler_output
        else:
            text_vec = out.last_hidden_state[:, 0, :]

        kg_vec = self.kg_mlp(kg_feature)

        # 计算 gate
        gate_in = torch.cat([text_vec, kg_vec], dim=1)
        g = torch.sigmoid(self.gate(gate_in))  # (batch, kg_hidden)

        # 门控后的 KG
        kg_vec_gated = kg_vec * g

        fusion = torch.cat([text_vec, kg_vec_gated], dim=1)
        logits = self.classifier(fusion)

        if return_gate_stats:
            # 返回门控均值，方便观察模型到底用没用 KG
            return logits, g.mean().detach()
        return logits


def train_one_epoch(model, loader, optimizer, criterion, epoch_idx: int, logger: logging.Logger):
    model.train()
    total_loss = 0.0
    gate_means = []

    pbar = tqdm(loader, desc=f"Epoch {epoch_idx} | Train", leave=False)
    for batch in pbar:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        kg_feature = batch["kg_feature"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        logits, g_mean = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            kg_feature=kg_feature,
            return_gate_stats=True
        )
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        gate_means.append(float(g_mean.cpu().item()))
        pbar.set_postfix(loss=f"{loss.item():.4f}", gate=f"{gate_means[-1]:.3f}")

    avg_loss = total_loss / max(len(loader), 1)
    avg_gate = float(np.mean(gate_means)) if gate_means else 0.0
 #   logger.info(f"Train gate_mean={avg_gate:.4f} (higher => more KG used)")
    return avg_loss


@torch.no_grad()
def eval_prf(model, loader):
    model.eval()
    preds, gold = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        kg_feature = batch["kg_feature"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        logits = model(input_ids=input_ids, attention_mask=attention_mask, kg_feature=kg_feature)
        p = torch.argmax(logits, dim=1)

        preds.extend(p.cpu().tolist())
        gold.extend(labels.cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, preds, average="macro", zero_division=0
    )
    return precision, recall, f1


def load_pkl_df(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, pd.DataFrame):
        return obj
    raise ValueError(f"PKL format not supported: {type(obj)}. 请确保 step7 保存的是 DataFrame。")


def log_env(logger: logging.Logger):
    logger.info(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        logger.info(f"GPU name: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version (torch): {torch.version.cuda}")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Hyperparams: batch_size={BATCH_SIZE}, epochs={EPOCHS}, lr={LR}, max_len={MAX_LEN}, "
                f"kg_hidden={KG_HIDDEN}, dropout={DROPOUT}, gate_bias_init={GATE_BIAS_INIT}")


def main():
    logger = setup_logger("step8_fusion_gate")
    start_time = time.time()
    log_env(logger)

    train_df = load_pkl_df(TRAIN_PKL)
    val_df   = load_pkl_df(VAL_PKL)
    test_df  = load_pkl_df(TEST_PKL)

    logger.info(f"Dataset sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    label2id = build_label2id_from_df(train_df)
    num_classes = len(label2id)
    logger.info(f"num_classes={num_classes}")
    logger.info(f"label2id sample: {list(label2id.items())[:10]}")

    kg_dim = int(np.asarray(train_df[KG_COL].iloc[0]).shape[0])
    logger.info(f"kg_feature_dim={kg_dim}")

    # tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_loader = DataLoader(KgFusionDataset(train_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(KgFusionDataset(val_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(KgFusionDataset(test_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=False)

    model = BertKgGateFusionModel(
        model_name=MODEL_NAME,
        num_classes=num_classes,
        kg_dim=kg_dim,
        kg_hidden=KG_HIDDEN,
        dropout=DROPOUT
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    best_val_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, criterion, epoch, logger)
        val_p, val_r, val_f1 = eval_prf(model, val_loader)
        ep_time = time.time() - ep_start

        logger.info(
            f"Epoch {epoch}/{EPOCHS} | train_loss={loss:.4f} | "
            f"VAL  P={val_p:.4f} | R={val_r:.4f} | F1={val_f1:.4f} | "
            f"epoch_time={ep_time:.1f}s"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            logger.info(f"Saved best fusion(gate) -> {BEST_MODEL_PATH} | best_val_f1={best_val_f1:.4f}")

    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True))
    test_p, test_r, test_f1 = eval_prf(model, test_loader)
    logger.info(f"TEST | fusion(gate) P={test_p:.4f} | R={test_r:.4f} | F1={test_f1:.4f}")

    total = time.time() - start_time
    logger.info(f"Done. Total time: {total:.1f}s")


if __name__ == "__main__":
    main()
