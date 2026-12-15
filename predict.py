import json
import torch
from tokenizers import Tokenizer

from dataset import EOS, collate
from model import Seq2SeqTransformer, ids_to_list
from preprocess import normalize_text
from train import get_device

CKPT_PATH = "ckpt/best.pt"
TOKENIZER_PATH = "tokenizer.json"


def load_model(ckpt_path, vocab_size, device):
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck["config"]
    model = Seq2SeqTransformer(vocab_size, cfg["d_model"], cfg["nhead"], cfg["layers"], cfg["ff"], cfg["dropout"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg["max_len"]


def keep_numbers_and_caps(raw_text, pred_text):
    """Giữ nguyên số, từ viết tắt (HUST, 2026) và chữ hoa đầu câu khi demo."""
    raw_words, pred_words = raw_text.split(), pred_text.split()
    if len(raw_words) != len(pred_words):
        return pred_text
    out = []
    for rw, pw in zip(raw_words, pred_words):
        if any(ch.isdigit() for ch in rw) or (len(rw) >= 2 and rw.isupper()):
            out.append(rw)
        elif rw[0].isupper():
            out.append(pw.capitalize())
        else:
            out.append(pw)
    return " ".join(out)


def correct_batch(model, tok, texts, device, max_len, batch_size=64):
    preds = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        items = [(tok.encode(t).ids[: max_len - 1] + [EOS], [0], [0]) for t in chunk]
        b = collate(items)
        out = model.greedy_decode(b["src_ids"].to(device), b["src_pad_mask"].to(device), max_len)
        preds += [tok.decode(ids_to_list(ids)) for ids in out.tolist()]
    return preds


def predict_file(model, tok, device, max_len, in_path, out_path):
    with open(in_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    preds = correct_batch(model, tok, [r["src"] for r in rows], device, max_len)
    with open(out_path, "w", encoding="utf-8") as f:
        for r, p in zip(rows, preds):
            r["pred"] = p
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã xuất {len(rows)} câu dự đoán ra {out_path}")


if __name__ == "__main__":
    device = get_device()
    tok = Tokenizer.from_file(TOKENIZER_PATH)
    model, max_len = load_model(CKPT_PATH, tok.get_vocab_size(), device)

    # 1. Xuất kết quả dự đoán trên 2 tập test để chấm điểm F1
    predict_file(model, tok, device, max_len, "data/test.jsonl", "pred_wiki.jsonl")
    predict_file(model, tok, device, max_len, "data/test_vsec.jsonl", "pred_vsec.jsonl")

    # 2. Chế độ gõ thử trực tiếp trên terminal để demo
    print("\n--- DEMO SỬA LỖI CHÍNH TẢ (gõ 'q' để thoát) ---")
    while True:
        raw = input("\nNhập câu sai: ").strip()
        if raw.lower() == "q":
            break
        norm = normalize_text(raw)
        pred = correct_batch(model, tok, [norm], device, max_len)[0]
        print("Câu đã sửa :", keep_numbers_and_caps(raw, pred))