"""Bước 4: chấm điểm trên train/test.
- Chấm điểm:          python evaluate.py
- Gõ thử từng câu:    python evaluate.py demo
"""
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

import torch
from tokenizers import Tokenizer

from data import TONES, load, normalize_text
from model import EOS, Seq2SeqTransformer
from train import DEVICE, MAX_LEN, pad


def correct(model, tok, texts):
    """Đưa câu qua Transformer, mỗi lần 64 câu."""
    preds = []
    for i in range(0, len(texts), 64):
        src = pad([tok.encode(t).ids[:MAX_LEN - 1] + [EOS] for t in texts[i:i + 64]])
        out = model.generate(src.to(DEVICE), MAX_LEN)
        preds += tok.decode_batch(out.tolist())        # tự bỏ <s>, </s>, <pad>
    return preds


def get_edits(src, other):
    """So 2 câu -> {(đầu, cuối) trong câu gốc: âm tiết thay vào}. Chỗ khác nhau = chỗ lỗi."""
    edits = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src, other).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            edits.update({(i, i + 1): (other[j],) for i, j in zip(range(i1, i2), range(j1, j2))})
        elif tag != "equal":
            edits[(i1, i2)] = tuple(other[j1:j2])
    return edits


def strip_marks(word, marks=None):
    """Bỏ các dấu trong marks (mặc định: bỏ mọi dấu, đ -> d)."""
    nfd = unicodedata.normalize("NFD", word)
    if marks is None:
        return "".join(c for c in nfd if not unicodedata.combining(c)).replace("đ", "d")
    return "".join(c for c in nfd if c not in marks)


def error_type(wrong, right):
    """Phân loại 1 lỗi: wrong, right là danh sách âm tiết trước và sau khi sửa."""
    if len(wrong) != 1 or len(right) != 1:
        return "thừa/thiếu/tách/gộp từ"
    if strip_marks(wrong[0], TONES) == strip_marks(right[0], TONES):
        return "dấu thanh"
    if strip_marks(wrong[0]) == strip_marks(right[0]):
        return "dấu mũ/móc/đ"
    return "chữ cái"


def show(src, pred):
    """In câu có đánh dấu chỗ sai: [sai → đúng | loại lỗi]."""
    out, last = [], 0
    for (i, j), new in get_edits(src, pred).items():
        wrong = src[i:j]
        out += src[last:i] + [f"[{' '.join(wrong) or '∅'} → {' '.join(new) or '∅'} | {error_type(wrong, new)}]"]
        last = j
    print(" ".join(out + src[last:]))


def score(name, rows, preds):
    total, ok = Counter(), Counter()
    n_gold = n_pred = detected = fixed = exact = unchanged = 0
    for r, pred in zip(rows, preds):
        src, tgt, pred = r["src"].split(), r["tgt"].split(), pred.split()
        gold, guess = get_edits(src, tgt), get_edits(src, pred)
        n_gold += len(gold)
        n_pred += len(guess)
        detected += len(gold.keys() & guess.keys())     # tìm đúng chỗ sai
        fixed += len(gold.items() & guess.items())      # đúng chỗ và sửa đúng
        exact += pred == tgt
        unchanged += src == tgt
        for (i, j), new in gold.items():                # thống kê theo loại lỗi
            kind = error_type(src[i:j], new)
            total[kind] += 1
            ok[kind] += guess.get((i, j)) == new

    print(f"\n=== {name} ({len(rows)} câu) ===")
    for label, tp in [("Detection ", detected), ("Correction", fixed)]:
        p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
        print(f"{label}: Precision {p:.2%} | Recall {r:.2%} | F1 {2 * p * r / max(p + r, 1e-9):.2%}")
    print(f"Đúng cả câu: {exact / len(rows):.2%} (nếu không sửa gì: {unchanged / len(rows):.2%})")
    for kind, n in total.most_common():
        print(f"  {kind}: sửa đúng {ok[kind]}/{n} ({ok[kind] / n:.2%})")


if __name__ == "__main__":
    tok = Tokenizer.from_file("tokenizer.json")
    model = Seq2SeqTransformer(tok.get_vocab_size())
    model.load_state_dict(torch.load("ckpt/best.pt", map_location="cpu")["model"])
    model.to(DEVICE).eval()

    if "demo" in sys.argv:
        while (text := input("\nNhập câu sai (q để thoát): ").strip()) != "q":
            norm = normalize_text(text)
            show(norm.split(), correct(model, tok, [norm])[0].split())
    else:
        for name, rows in [("TRAIN (tối đa 2000 câu)", load("data/train.jsonl")[:2000]),
                           ("TEST WIKI", load("data/test.jsonl")),
                           ("TEST VSEC", load("data/test_vsec.jsonl"))]:
            score(name, rows, correct(model, tok, [r["src"] for r in rows]))