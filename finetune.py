"""Bước 3b: train tiếp từ ckpt/best.pt, mỗi epoch tự tạo thêm lỗi mới từ câu đúng.
Chạy: python finetune.py   (bản cũ được giữ ở ckpt/best_goc.pt)"""
import os
import random
import shutil
import unicodedata

import torch
import torch.nn as nn
from tokenizers import Tokenizer

from data import TONES, load, normalize_tone
from model import PAD, Seq2SeqTransformer
from train import DEVICE, make_loader, run_epoch

EPOCHS, LR = 8, 1e-4
# "^" = đầu âm tiết, "$" = cuối âm tiết
SWAPS = [("^ch", "^tr"), ("^s", "^x"), ("^gi", "^d"), ("^d", "^r"), ("^l", "^n"),
         ("^ngh", "^ng"), ("n$", "ng$"), ("c$", "t$"), ("i$", "y$")]


def noisy_word(w):
    """Làm sai 1 âm tiết theo 4 kiểu lỗi hay gặp."""
    if not w.isalpha():
        return w
    kind = random.choices(["thanh", "mu", "chu", "go"], [40, 15, 30, 15])[0]
    nfd = unicodedata.normalize("NFD", w)
    if kind == "thanh":                                  # đổi / mất dấu thanh
        base = unicodedata.normalize("NFC", "".join(c for c in nfd if c not in TONES))
        vowels = [i for i, c in enumerate(base) if c in "aăâeêioôơuưy"]
        if not vowels:
            return w
        i = vowels[-1] + 1
        return normalize_tone(unicodedata.normalize("NFC", base[:i] + random.choice(["", *TONES]) + base[i:]))
    if kind == "mu":                                     # mất mũ / móc / gạch của đ
        plain = "".join(c for c in nfd if c not in "\u0302\u0306\u031b").replace("đ", "d")
        return unicodedata.normalize("NFC", plain)
    if kind == "chu":                                    # nhầm phụ âm / vần
        x = f"^{w}$"
        pairs = [(a, b) for a, b in SWAPS if a in x or b in x]
        if not pairs:
            return w
        a, b = random.choice(pairs)
        return (x.replace(a, b) if a in x else x.replace(b, a)).strip("^$")
    i = random.randrange(len(w))                         # gõ thiếu / thừa / đảo chữ
    return random.choice([w[:i] + w[i + 1:], w[:i] + w[i] + w[i:], w[:i] + w[i:i + 2][::-1] + w[i + 2:]]) or w


def noisy_sentence(text, p=0.15):
    words = [noisy_word(w) if random.random() < p else w for w in text.split()]
    out = words[:1]
    for w in words[1:]:
        if random.random() < 0.01:                       # lỗi dính chữ
            out[-1] += w
        else:
            out.append(w)
    return " ".join(out)


def main():
    random.seed(42)
    torch.manual_seed(42)
    if not os.path.exists("ckpt/best_goc.pt"):
        shutil.copy("ckpt/best.pt", "ckpt/best_goc.pt")

    tok = Tokenizer.from_file("tokenizer.json")
    rows = load("data/train.jsonl") + load("data/finetune_vsec.jsonl")
    val_loader = make_loader(load("data/valid.jsonl"), tok)

    model = Seq2SeqTransformer(tok.get_vocab_size()).to(DEVICE)
    model.load_state_dict(torch.load("ckpt/best.pt", map_location=DEVICE)["model"])
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    best = run_epoch(model, val_loader, loss_fn)
    print(f"Val loss ban đầu: {best:.4f}")
    for epoch in range(1, EPOCHS + 1):
        new_rows = [{"src": noisy_sentence(r["tgt"]), "tgt": r["tgt"]} for r in rows]
        train_loss = run_epoch(model, make_loader(rows + new_rows, tok, shuffle=True), loss_fn, opt, sched)
        val_loss = run_epoch(model, val_loader, loss_fn)
        print(f"Epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f}", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict()}, "ckpt/best.pt")


if __name__ == "__main__":
    main()
    