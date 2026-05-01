# -*- coding: utf-8 -*-
import os
import json
import time
import logging
from datetime import datetime

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from tqdm import tqdm

from sklearn.metrics import precision_recall_fscore_support

# =========================
# 0) 路径配置（只改这里即可）
# =========================
PROJECT_ROOT = r"D:\学校\小毕设\KG_ShortText_Classify - fix"
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "processed")
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

TRAIN_CSV = os.path.join(DATA_DIR, "train_final.csv")
VAL_CSV   = os.path.join(DATA_DIR, "val_final.csv")
TEST_CSV  = os.path.join(DATA_DIR, "test_final.csv")

LABEL2ID_JSON = os.path.join(MODEL_DIR, "label2id.json")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "bert_baseline_best.pth")

TEXT_COL = "text"
LABEL_COL = "label"

# =========================
# 1) 模型与训练参数
# =========================
MODEL_NAME = "bert-base-chinese"
BATCH_SIZE = 32
EPOCHS = 5
LR = 2e-5
MAX_LEN = 80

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


class TextClsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, label2id: dict, max_len: int):
        self.texts = df[TEXT_COL].astype(str).tolist()
        self.labels = df[LABEL_COL].astype(str).tolist()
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
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.label2id[self.labels[idx]], dtype=torch.long),
        }


def build_label2id(train_df: pd.DataFrame) -> dict:
    labels = sorted(train_df[LABEL_COL].astype(str).unique().tolist())
    return {lab: i for i, lab in enumerate(labels)}


def save_label2id(label2id: dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)


def train_one_epoch(model, loader, optimizer, epoch_idx: int):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc=f"Epoch {epoch_idx} | Train", leave=False)
    for batch in pbar:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = out.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def eval_prf(model, loader):
    """
    输出你要的三项：
    - P: macro precision
    - R: macro recall
    - F1: macro f1
    """
    model.eval()
    preds, gold = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        out = model(input_ids=input_ids, attention_mask=attention_mask)
        p = torch.argmax(out.logits, dim=1)

        preds.extend(p.cpu().tolist())
        gold.extend(labels.cpu().tolist())

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, preds, average="macro", zero_division=0
    )
    return precision, recall, f1


def log_env(logger: logging.Logger):
    logger.info(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        logger.info(f"GPU name: {torch.cuda.get_device_name(0)}")
        logger.info(f"CUDA version (torch): {torch.version.cuda}")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info(f"Hyperparams: batch_size={BATCH_SIZE}, epochs={EPOCHS}, lr={LR}, max_len={MAX_LEN}")


def main():
    logger = setup_logger("step6_baseline")
    start_time = time.time()
    log_env(logger)

    train_df = pd.read_csv(TRAIN_CSV)
    val_df   = pd.read_csv(VAL_CSV)
    test_df  = pd.read_csv(TEST_CSV)

    logger.info(f"Dataset sizes: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    label2id = build_label2id(train_df)
    save_label2id(label2id, LABEL2ID_JSON)
    logger.info(f"num_classes={len(label2id)}")
    logger.info(f"label2id sample: {list(label2id.items())[:10]}")

    # 安全检查：val/test 不应出现 train 中没有的 label
    train_labels = set(label2id.keys())
    for name, df in [("val", val_df), ("test", test_df)]:
        extra = set(df[LABEL_COL].astype(str).unique().tolist()) - train_labels
        if extra:
            raise ValueError(f"{name} 集出现训练集中没有的标签：{sorted(list(extra))[:20]}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_loader = DataLoader(TextClsDataset(train_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(TextClsDataset(val_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(TextClsDataset(test_df, tokenizer, label2id, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(label2id)
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LR)

    best_val_f1 = -1.0
    for epoch in range(1, EPOCHS + 1):
        ep_start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer, epoch)
        val_p, val_r, val_f1 = eval_prf(model, val_loader)
        ep_time = time.time() - ep_start

        logger.info(
            f"Epoch {epoch}/{EPOCHS} | train_loss={loss:.4f} | "
            f"VAL  P={val_p:.4f} | R={val_r:.4f} | F1={val_f1:.4f} | "
            f"epoch_time={ep_time:.1f}s"
        )

        # 按 val_f1 保存最优（更符合你要的指标）
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            logger.info(f"Saved best baseline -> {BEST_MODEL_PATH} | best_val_f1={best_val_f1:.4f}")

    # TEST（加载 best）
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=True))
    test_p, test_r, test_f1 = eval_prf(model, test_loader)
    logger.info(f"TEST | baseline P={test_p:.4f} | R={test_r:.4f} | F1={test_f1:.4f}")

    total = time.time() - start_time
    logger.info(f"Done. Total time: {total:.1f}s")


if __name__ == "__main__":
    main()
