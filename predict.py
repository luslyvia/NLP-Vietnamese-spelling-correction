"""
Dùng mô hình đã train để sửa lỗi: đọc file jsonl có "src" (và có thể có "tgt"),
ghi ra file mới có thêm trường "pred" -> đầu vào cho bước tính metric.

Chạy:
    python predict.py --ckpt ckpt/best.pt --tokenizer tokenizer.json --input data/test.jsonl --output pred.jsonl
    python predict.py --ckpt ckpt/best.pt --tokenizer tokenizer.json --text "hôm nay tôi đi hocj"
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from dataset import EOS, collate
from model import Seq2SeqTransformer, ids_to_list
from preprocess import normalize_text
from train import get_device


def load_model(ckpt_path, vocab_size, device):
    ck = torch.load(ckpt_path, map_location=device)
    a = ck["args"]
    model = Seq2SeqTransformer(vocab_size, a["d_model"], a["nhead"], a["layers"], a["ff"], a["dropout"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), a["max_len"]


def correct(model, tok, texts, device, max_len, batch_size=64):
    preds = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        items = []
        for t in chunk:
            ids = tok.encode(t).ids[: max_len - 1] + [EOS]
            items.append((ids, [0], [0]))          # tgt không dùng khi dự đoán
        b = collate(items)
        out = model.greedy_decode(b["src_ids"].to(device), b["src_pad_mask"].to(device),
                                  max_len=max_len)
        preds += [tok.decode(ids_to_list(ids)) for ids in out.tolist()]
        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")
    print()
    return preds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--input", default=None)
    ap.add_argument("--output", default="pred.jsonl")
    ap.add_argument("--text", default=None, help="Sửa thử 1 câu")
    args = ap.parse_args()

    device = get_device()
    tok = Tokenizer.from_file(args.tokenizer)
    model, max_len = load_model(args.ckpt, tok.get_vocab_size(), device)

    if args.text:
        src = normalize_text(args.text)           # tiền xử lý giống lúc train
        print(correct(model, tok, [src], device, max_len)[0])
        return

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    preds = correct(model, tok, [r["src"] for r in rows], device, max_len)
    with open(args.output, "w", encoding="utf-8") as f:
        for r, p in zip(rows, preds):
            r["pred"] = p
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Đã ghi {len(rows)} dòng vào {args.output}")


if __name__ == "__main__":
    main()
