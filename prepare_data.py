import csv
import json
import os
import random
from datasets import load_dataset
from preprocess import normalize_text

# 1. Cấu hình cơ bản (cần đổi thư mục thì sửa thẳng ở đây)
WIKI_DIR = "./wiki_preprocessing"
OUT_DIR = "data"
MAX_SYLLABLES = 150
SEED = 42

os.makedirs(OUT_DIR, exist_ok=True)


# 2. Hàm làm sạch và lưu danh sách cặp câu ra file .jsonl
def process_and_save(pairs, out_path):
    clean_rows = []
    seen = set()

    for src, tgt in pairs:
        src = normalize_text(src, lowercase=True)
        tgt = normalize_text(tgt, lowercase=True)

        if not src or not tgt:
            continue
        if len(src.split()) > MAX_SYLLABLES:
            continue
        if (src, tgt) in seen:
            continue

        seen.add((src, tgt))
        clean_rows.append({"src": src, "tgt": tgt})

    with open(out_path, "w", encoding="utf-8") as f:
        for row in clean_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Đã lưu {out_path}: {len(clean_rows)} câu")


# 3. Đọc 3 file Wiki CSV -> xuất ra train / val / test
wiki_files = {
    "train.jsonl": "Wiki_train.csv",
    "val.jsonl": "Wiki_validation.csv",
    "test.jsonl": "Wiki_test.csv",
}

for out_name, csv_name in wiki_files.items():
    csv_path = os.path.join(WIKI_DIR, csv_name)
    pairs = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            pairs.append((row["noisy_text"] or "", row["clean_text"] or ""))

    process_and_save(pairs, os.path.join(OUT_DIR, out_name))


# 4. Tải VSEC từ Hugging Face -> chia 70% fine-tune / 30% test
ds = load_dataset("nguyenthanhasia/vsec-vietnamese-spell-correction")
vsec_pairs = []
for split in ds:
    for text, corrected in zip(ds[split]["text"], ds[split]["corrected_text"]):
        vsec_pairs.append((text, corrected))

random.seed(SEED)
random.shuffle(vsec_pairs)

cut = int(len(vsec_pairs) * 0.3)
process_and_save(vsec_pairs[:cut], os.path.join(OUT_DIR, "test_vsec.jsonl"))
process_and_save(vsec_pairs[cut:], os.path.join(OUT_DIR, "finetune_vsec.jsonl"))