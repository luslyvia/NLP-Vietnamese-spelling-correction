"""Bước 1: làm sạch dữ liệu thô -> các file data/*.jsonl (mỗi dòng: câu sai, câu đúng)."""
import csv
import json
import os
import random
import re
import unicodedata

TONES = "\u0301\u0300\u0309\u0303\u0323"          # sDưới đây là đánh giá chi tiết từng phần để bạn thấy rõ hai bản khác nhau ở đâu.ắc, huyền, hỏi, ngã, nặng
PUNCT = r"[.,;:!?…()\[\]{}\"“”‘’«»]"


def normalize_tone(word):
    """Đặt dấu thanh của 1 âm tiết về đúng vị trí (cuả -> của, hoà -> hòa)."""
    nfd = unicodedata.normalize("NFD", word)
    tones = [c for c in nfd if c in TONES]
    if not word.isalpha() or len(tones) != 1:
        return word
    base = unicodedata.normalize("NFC", "".join(c for c in nfd if c not in TONES))

    # Vị trí các nguyên âm ("u" trong "qu" và "i" trong "gi" là phụ âm đầu)
    v = [i for i, c in enumerate(base) if c in "aăâeêioôơuưy"]
    if base.startswith("qu") or (base.startswith("gi") and len(v) > 1):
        v = [i for i in v if i != 1]
    if not v or v[-1] - v[0] != len(v) - 1:        # từ nước ngoài -> giữ nguyên
        return word

    marked = [i for i in v if base[i] in "ăâêôơư"]
    if marked:                                     # ưu tiên chữ có mũ/móc: trường
        pos = marked[-1]
    elif len(v) == 3 or (len(v) == 2 and v[-1] < len(base) - 1):
        pos = v[1]                                 # ngoài, toán
    else:
        pos = v[0]                                 # bà, hòa, của
    toned = unicodedata.normalize("NFC", base[pos] + tones[0])
    return base[:pos] + toned + base[pos + 1:]


def normalize_text(text):
    """Chuẩn hóa Unicode, bỏ emoji/ký tự điều khiển, viết thường, tách dấu câu, chuẩn hóa dấu thanh."""
    text = re.sub(r"[\n\r\t]", " ", unicodedata.normalize("NFC", text))
    text = "".join(c for c in text if unicodedata.category(c) not in ("So", "Cc", "Cf", "Co", "Cs"))
    text = re.sub(rf"(?<!\d){PUNCT}|{PUNCT}(?!\d)", r" \g<0> ", text.lower())   # giữ số 3.5
    return " ".join(normalize_tone(w) for w in text.split())


def save(pairs, path):
    """Làm sạch, bỏ câu rỗng / quá dài / trùng lặp rồi ghi ra file."""
    rows = dict.fromkeys((normalize_text(s), normalize_text(t)) for s, t in pairs)
    rows = [(s, t) for s, t in rows if s and t and len(s.split()) <= 150]
    with open(path, "w", encoding="utf-8") as f:
        for s, t in rows:
            f.write(json.dumps({"src": s, "tgt": t}, ensure_ascii=False) + "\n")
    print(f"{path}: {len(rows)} câu")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    from datasets import load_dataset

    os.makedirs("data", exist_ok=True)

    # Wiki: train / validation / test
    for csv_name, out in [("train", "train"), ("validation", "val"), ("test", "test")]:
        with open(f"wiki_preprocessing/Wiki_{csv_name}.csv", encoding="utf-8-sig", newline="") as f:
            pairs = [(r["noisy_text"] or "", r["clean_text"] or "") for r in csv.DictReader(f)]
        save(pairs, f"data/{out}.jsonl")

    # VSEC: 30% để test, 70% để train thêm
    ds = load_dataset("nguyenthanhasia/vsec-vietnamese-spell-correction")
    pairs = [p for split in ds for p in zip(ds[split]["text"], ds[split]["corrected_text"])]
    random.seed(42)
    random.shuffle(pairs)
    cut = int(len(pairs) * 0.3)
    save(pairs[:cut], "data/test_vsec.jsonl")
    save(pairs[cut:], "data/finetune_vsec.jsonl")
