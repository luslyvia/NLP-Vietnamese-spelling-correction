"""Fine-tune vinai/bartpho-syllable trên tập dữ liệu hiện có -> ckpt/bartpho_best."""
import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_cosine_schedule_with_warmup

from data import load

MODEL_NAME = "vinai/bartpho-syllable"
BATCH_SIZE, GRAD_ACCUM, EPOCHS, LR, MAX_LEN = 16, 2, 4, 3e-5, 200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_collate(tok):
    def collate(batch):
        srcs = [r["src"] for r in batch]
        tgts = [r["tgt"] for r in batch]
        enc = tok(srcs, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt")
        labels = tok(text_target=tgts, max_length=MAX_LEN, truncation=True, padding=True, return_tensors="pt").input_ids
        labels[labels == tok.pad_token_id] = -100      # bỏ qua pad khi tính loss
        enc["labels"] = labels
        return enc
    return collate


def run_epoch(model, loader, opt=None, sched=None, scaler=None):
    model.train(opt is not None)
    total = 0.0
    if opt:
        opt.zero_grad()

    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.set_grad_enabled(opt is not None):
            with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
                loss = model(**batch).loss
            if opt:
                scaler.scale(loss / GRAD_ACCUM).backward()
                if step % GRAD_ACCUM == 0 or step == len(loader):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad()
                    sched.step()
        total += loss.item()
    return total / len(loader)


def main():
    torch.manual_seed(42)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)

    val_path = "data/val.jsonl" if os.path.exists("data/val.jsonl") else "data/valid.jsonl"
    train_rows = load("data/train.jsonl") + (load("data/finetune_vsec.jsonl") if os.path.exists("data/finetune_vsec.jsonl") else [])
    val_rows = load(val_path)

    collate = make_collate(tok)
    train_loader = DataLoader(train_rows, BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_rows, BATCH_SIZE, shuffle=False, collate_fn=collate)

    total_steps = (len(train_loader) // GRAD_ACCUM + 1) * EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")

    best = float("inf")
    os.makedirs("ckpt/bartpho_best", exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        tr = run_epoch(model, train_loader, opt, sched, scaler)
        va = run_epoch(model, val_loader)
        print(f"Epoch {epoch}/{EPOCHS}: train {tr:.4f} | val {va:.4f}")
        if va < best:
            best = va
            model.save_pretrained("ckpt/bartpho_best")
            tok.save_pretrained("ckpt/bartpho_best")


if __name__ == "__main__":
    main()
