import json
import math
import os
import random
import time
import torch
import torch.nn as nn
from tokenizers import Tokenizer

from dataset import PAD, collate, encode_pair, make_loader
from model import Seq2SeqTransformer, ids_to_list

# Cấu hình dữ liệu & mô hình
TRAIN_FILES = ["data/train.jsonl", "data/finetune_vsec.jsonl"]
VAL_FILE = "data/val.jsonl"
TOKENIZER_PATH = "tokenizer.json"
EMB_PATH = "embedding.npy"  # Đổi thành None nếu muốn so sánh với khởi tạo ngẫu nhiên
OUT_DIR = "ckpt"

D_MODEL, NHEAD, LAYERS, FF, DROPOUT = 256, 4, 3, 1024, 0.1
BATCH_SIZE, LR, WARMUP, EPOCHS, MAX_LEN, PATIENCE = 32, 3e-4, 1000, 20, 200, 3
SEED = 42


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_lambda(warmup):
    def f(step):
        step += 1
        return min(step / warmup, math.sqrt(warmup / step))
    return f


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        logits = model(b["src_ids"], b["src_pad_mask"], b["tgt_in"], b["tgt_pad_mask"])
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), b["tgt_out"].reshape(-1))
        total += loss.item()
    return total / max(len(loader), 1)


@torch.no_grad()
def sample_exact_match(model, tok, rows, device, max_len):
    model.eval()
    correct, copy_correct = 0, 0
    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        batch = collate([encode_pair(tok, r["src"], r["tgt"]) for r in chunk])
        out = model.greedy_decode(batch["src_ids"].to(device), batch["src_pad_mask"].to(device), max_len)
        for j, (r, ids) in enumerate(zip(chunk, out.tolist())):
            pred = tok.decode(ids_to_list(ids))
            correct += pred == r["tgt"]
            copy_correct += r["src"] == r["tgt"]
            if i == 0 and j < 3:
                print(f"    SAI    : {r['src']}\n    ĐÚNG   : {r['tgt']}\n    MÔ HÌNH: {pred}\n")
    return correct / len(rows), copy_correct / len(rows)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = get_device()
    print(f"Thiết bị: {device}")

    tok = Tokenizer.from_file(TOKENIZER_PATH)
    train_loader = make_loader(TRAIN_FILES, tok, BATCH_SIZE, MAX_LEN, shuffle=True)
    val_loader = make_loader(VAL_FILE, tok, BATCH_SIZE, MAX_LEN, shuffle=False)
    with open(VAL_FILE, encoding="utf-8") as f:
        val_rows = [json.loads(line) for line in f][:200]

    model = Seq2SeqTransformer(tok.get_vocab_size(), D_MODEL, NHEAD, LAYERS, FF, DROPOUT).to(device)
    if EMB_PATH and os.path.exists(EMB_PATH):
        model.load_embedding(EMB_PATH, freeze=False)
        print(f"Đã nạp embedding từ {EMB_PATH}")

    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(WARMUP))
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)

    os.makedirs(OUT_DIR, exist_ok=True)
    best_path = os.path.join(OUT_DIR, "best.pt")
    best_val, bad_epochs = float("inf"), 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        t0, run_loss = time.time(), 0.0
        for i, b in enumerate(train_loader, 1):
            b = {k: v.to(device) for k, v in b.items()}
            logits = model(b["src_ids"], b["src_pad_mask"], b["tgt_in"], b["tgt_pad_mask"])
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), b["tgt_out"].reshape(-1))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()

            if i % 100 == 0:
                print(f"  epoch {epoch} | bước {i}/{len(train_loader)} | loss {run_loss / i:.4f}")

        val_loss = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch}: train loss {run_loss / len(train_loader):.4f} | val loss {val_loss:.4f} | {time.time() - t0:.0f}s")
        em, copy_em = sample_exact_match(model, tok, val_rows, device, MAX_LEN)
        print(f"  Exact match (200 câu val): mô hình {em:.1%} | để nguyên câu sai {copy_em:.1%}")

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            torch.save({
                "model": model.state_dict(),
                "config": {"d_model": D_MODEL, "nhead": NHEAD, "layers": LAYERS, "ff": FF, "dropout": DROPOUT, "max_len": MAX_LEN},
            }, best_path)
            print("  -> Đã lưu best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print(f"Val loss không giảm {PATIENCE} epoch liên tiếp -> dừng sớm")
                break


if __name__ == "__main__":
    main()