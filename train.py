"""Bước 3: huấn luyện, giữ lại mô hình có val loss thấp nhất (ckpt/best.pt)."""
import os

import numpy as np
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from data import load
from model import BOS, EOS, PAD, Seq2SeqTransformer

BATCH_SIZE, LR, WARMUP, EPOCHS, MAX_LEN = 32, 3e-4, 1000, 20, 200
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def pad(seqs):
    return pad_sequence([torch.tensor(s) for s in seqs], batch_first=True, padding_value=PAD)


def collate(batch):
    src, tgt = zip(*batch)
    return pad(src), pad(tgt)


def make_loader(rows, tok, shuffle=False):
    data = [(tok.encode(r["src"]).ids + [EOS], [BOS] + tok.encode(r["tgt"]).ids + [EOS]) for r in rows]
    data = [(s, t) for s, t in data if len(s) <= MAX_LEN and len(t) <= MAX_LEN + 1]
    return DataLoader(data, BATCH_SIZE, shuffle=shuffle, collate_fn=collate)


def run_epoch(model, loader, loss_fn, opt=None, sched=None):
    """Có opt thì train, không có thì chỉ tính loss."""
    model.train(opt is not None)
    total = 0.0
    for src, tgt in loader:
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        with torch.set_grad_enabled(opt is not None):
            logits = model(src, tgt[:, :-1])            # đưa vào:   <s> a b c
            loss = loss_fn(logits.flatten(0, 1), tgt[:, 1:].flatten())   # đoán: a b c </s>
        if opt:
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        total += loss.item()
    return total / len(loader)


def main():
    torch.manual_seed(42)
    tok = Tokenizer.from_file("tokenizer.json")
    train_loader = make_loader(load("data/train.jsonl") + load("data/finetune_vsec.jsonl"), tok, shuffle=True)
    val_loader = make_loader(load("data/valid.jsonl"), tok)

    model = Seq2SeqTransformer(tok.get_vocab_size(), pretrained_emb=np.load("embedding.npy")).to(DEVICE)

    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    # Learning rate tăng dần trong WARMUP bước đầu rồi giảm dần
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: min((step + 1) / WARMUP, (WARMUP / (step + 1)) ** 0.5))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    os.makedirs("ckpt", exist_ok=True)
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, loss_fn, opt, sched)
        val_loss = run_epoch(model, val_loader, loss_fn)
        print(f"Epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict()}, "ckpt/best.pt")


if __name__ == "__main__":
    main()
