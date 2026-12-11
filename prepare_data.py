"""
Chuẩn bị dữ liệu cặp (câu sai, câu đúng) cho mô hình.

Nguồn dữ liệu:
  - Mặc định: bộ VSEC trên Hugging Face (nguyenthanhasia/vsec-vietnamese-spell-correction),
    cột "text" = câu sai, "corrected_text" = câu đúng.
  - Hoặc file JSONL của nhóm (sau này khi có dữ liệu tự crawl + sinh lỗi), mỗi dòng
    {"src": "...", "tgt": "..."}  ->  dùng --input_jsonl

Đầu ra: data/train.jsonl, data/val.jsonl, data/test.jsonl, mỗi dòng {"src": ..., "tgt": ...}

Chạy:
    pip install datasets
    python prepare_data.py --out data
    python prepare_data.py --input_jsonl my_pairs.jsonl --out data_own
"""
import argparse
import json
import os
import random

from preprocess import normalize_text

HF_NAME = "nguyenthanhasia/vsec-vietnamese-spell-correction"


def load_pairs(args):
    if args.input_jsonl:
        with open(args.input_jsonl, encoding="utf-8") as f:
            return [(r["src"], r["tgt"]) for r in map(json.loads, f)]

    from datasets import load_dataset
    ds = load_dataset(HF_NAME)
    pairs = []
    for split in ds:                                  # bộ VSEC thường chỉ có 1 split
        cols = ds[split].column_names
        if "text" not in cols or "corrected_text" not in cols:
            raise ValueError(f"Không thấy cột text/corrected_text, các cột hiện có: {cols}")
        pairs += list(zip(ds[split]["text"], ds[split]["corrected_text"]))
    return pairs


def stats(name, rows):
    n = len(rows)
    if n == 0:
        print(f"{name}: 0 câu")
        return
    src_len = [len(r["src"].split()) for r in rows]
    same_len = sum(len(r["src"].split()) == len(r["tgt"].split()) for r in rows)
    diff = sum(
        sum(a != b for a, b in zip(r["src"].split(), r["tgt"].split()))
        for r in rows if len(r["src"].split()) == len(r["tgt"].split())
    )
    print(f"{name}: {n} câu | trung bình {sum(src_len) / n:.1f} âm tiết/câu | "
          f"{same_len / n:.1%} câu có số âm tiết src = tgt | "
          f"{diff} âm tiết khác nhau (trong các câu cùng độ dài)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_jsonl", default=None)
    ap.add_argument("--out", default="data")
    ap.add_argument("--val_ratio", type=float, default=0.1)
    ap.add_argument("--test_ratio", type=float, default=0.1)
    ap.add_argument("--max_syllables", type=int, default=150)
    ap.add_argument("--keep_case", action="store_true", help="Không chuyển về chữ thường")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = load_pairs(args)
    print(f"Đọc được {len(raw)} cặp câu")

    rows, seen = [], set()
    for src, tgt in raw:
        src = normalize_text(src, lowercase=not args.keep_case)
        tgt = normalize_text(tgt, lowercase=not args.keep_case)
        if not src or not tgt:
            continue
        if len(src.split()) > args.max_syllables:
            continue
        if (src, tgt) in seen:                            # bỏ cặp trùng
            continue
        seen.add((src, tgt))
        rows.append({"src": src, "tgt": tgt})
    print(f"Còn {len(rows)} cặp sau khi tiền xử lý, lọc độ dài và bỏ trùng")

    random.Random(args.seed).shuffle(rows)
    n_test = int(len(rows) * args.test_ratio)
    n_val = int(len(rows) * args.val_ratio)
    splits = {
        "test": rows[:n_test],
        "val": rows[n_test:n_test + n_val],
        "train": rows[n_test + n_val:],
    }

    os.makedirs(args.out, exist_ok=True)
    for name, part in splits.items():
        with open(os.path.join(args.out, f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats(name, part)


if __name__ == "__main__":
    main()
