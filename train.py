"""
Train Transformer seq2seq từ đầu cho bài toán sửa lỗi chính tả.

Chạy:
    python train.py --train data/train.jsonl --val data/val.jsonl --tokenizer tokenizer.json --out ckpt
    # Bị ngắt (Colab/Kaggle) -> chạy lại y nguyên lệnh, thêm --resume
    # Debug nhanh trên máy yếu:
    python train.py ... --d_model 128 --nhead 4 --ff 512 --batch_size 16 --epochs 2 --limit 1000

Mỗi epoch in ra: loss train, loss val, và độ chính xác cả câu (exact match) trên một phần tập val,
so với mốc "để nguyên câu sai". Nếu mô hình chỉ học cách chép lại câu vào, exact match sẽ
không vượt được mốc này.

Lưu: <out>/last.pt (để train tiếp) và <out>/best.pt (loss val thấp nhất, dùng để dự đoán).
"""
import argparse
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


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_jsonl(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def lr_lambda(warmup):
    # Tăng tuyến tính trong `warmup` bước đầu, sau đó giảm theo 1/sqrt(step)
    def f(step):
        step = step + 1
        return min(step / warmup, math.sqrt(warmup / step))
    return f


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, n = 0.0, 0
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        logits = model(b["src_ids"], b["src_pad_mask"], b["tgt_in"], b["tgt_pad_mask"])
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), b["tgt_out"].reshape(-1))
        total += loss.item()
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def sample_exact_match(model, tok, rows, device, max_len, batch_size=32, show=3):
    """Sinh câu cho `rows`, trả về (exact match của mô hình, exact match nếu để nguyên câu sai)."""
    model.eval()
    correct, copy_correct = 0, 0
    for i in range(0, len(rows), batch_size):
        chunk = rows[i:i + batch_size]
        batch = collate([encode_pair(tok, r["src"], r["tgt"]) for r in chunk])
        out = model.greedy_decode(batch["src_ids"].to(device), batch["src_pad_mask"].to(device),
                                  max_len=max_len)
        for j, (r, ids) in enumerate(zip(chunk, out.tolist())):
            pred = tok.decode(ids_to_list(ids))
            correct += pred == r["tgt"]
            copy_correct += r["src"] == r["tgt"]
            if i == 0 and j < show:
                print(f"    SAI : {r['src']}\n    ĐÚNG: {r['tgt']}\n    MÔ HÌNH: {pred}\n")
    return correct / len(rows), copy_correct / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", default="ckpt")
    # mô hình (mặc định theo bảng 3 của VSEC)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.1)
    # train
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max_len", type=int, default=200)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=3, help="Dừng sớm sau N epoch val loss không giảm")
    ap.add_argument("--save_every", type=int, default=1000, help="Lưu last.pt mỗi N bước")
    ap.add_argument("--eval_samples", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="Chỉ dùng N câu train (để debug)")
    # embedding tự train (thí nghiệm E3)
    ap.add_argument("--init_embedding", default=None, help="File .npy [vocab, d_model]")
    ap.add_argument("--freeze_embedding", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    use_amp = device == "cuda"
    print(f"Thiết bị: {device} | mixed precision: {use_amp}")

    tok = Tokenizer.from_file(args.tokenizer)
    train_loader = make_loader(args.train, tok, args.batch_size, args.max_len, shuffle=True)
    if args.limit:
        train_loader.dataset.items = train_loader.dataset.items[:args.limit]
    val_loader = make_loader(args.val, tok, args.batch_size, args.max_len, shuffle=False)
    val_rows = read_jsonl(args.val, args.eval_samples)

    model = Seq2SeqTransformer(tok.get_vocab_size(), args.d_model, args.nhead, args.layers,
                               args.ff, args.dropout).to(device)
    if args.init_embedding:
        model.load_embedding(args.init_embedding, freeze=args.freeze_embedding)
        print(f"Khởi tạo embedding từ {args.init_embedding} (freeze={args.freeze_embedding})")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Số tham số train được: {n_params / 1e6:.1f}M")

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(args.warmup))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)

    os.makedirs(args.out, exist_ok=True)
    last_path, best_path = os.path.join(args.out, "last.pt"), os.path.join(args.out, "best.pt")
    start_epoch, step, best_val, bad_epochs = 0, 0, float("inf"), 0

    def save(path, epoch):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch":    epoch, "step": step, "best_val": best_val,
                    "bad_epochs": bad_epochs, "args": vars(args)}, path)

    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step = ck["epoch"], ck["step"]
        best_val, bad_epochs = ck["best_val"], ck["bad_epochs"]
        print(f"Train tiếp từ epoch {start_epoch + 1}, bước {step}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for i, b in enumerate(train_loader, 1):
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(b["src_ids"], b["src_pad_mask"], b["tgt_in"], b["tgt_pad_mask"])
                loss = loss_fn(logits.reshape(-1, logits.size(-1)).float(),
                               b["tgt_out"].reshape(-1))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += loss.item()
            if i % 100 == 0:
                print(f"  epoch {epoch + 1} | bước {i}/{len(train_loader)} | "
                      f"loss {run_loss / i:.4f} | lr {sched.get_last_lr()[0]:.2e}")
            if step % args.save_every == 0:
                save(last_path, epoch)          # train tiếp sẽ bắt đầu lại epoch này

        val_loss = evaluate(model, val_loader, loss_fn, device)
        print(f"Epoch {epoch + 1}: train loss {run_loss / max(i, 1):.4f} | val loss {val_loss:.4f} | "
              f"{time.time() - t0:.0f}s")
        em, copy_em = sample_exact_match(model, tok, val_rows, device, args.max_len)
        print(f"  Exact match trên {len(val_rows)} câu val: mô hình {em:.1%} | "
              f"để nguyên câu sai {copy_em:.1%}")

        if val_loss < best_val:
            best_val, bad_epochs = val_loss, 0
            save(best_path, epoch + 1)
            print("  -> lưu best.pt")
        else:
            bad_epochs += 1
        save(last_path, epoch + 1)
        if bad_epochs >= args.patience:
            print(f"Val loss không giảm {args.patience} epoch liên tiếp -> dừng sớm")
            break


if __name__ == "__main__":
    main()
