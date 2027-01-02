"""Chấm điểm & demo BARTpho.
- Chấm điểm: python evaluate_bartpho.py
- Demo gõ câu: python evaluate_bartpho.py demo
"""
import os
import sys
from difflib import SequenceMatcher

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from data import load, normalize_text

CKPT = "ckpt/bartpho_best"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def correct(model, tok, texts, batch_size=32):
    preds = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], max_length=200, truncation=True, padding=True, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("cuda", enabled=DEVICE == "cuda"):
            out = model.generate(**enc, max_new_tokens=200, num_beams=4)
        preds += tok.batch_decode(out, skip_special_tokens=True)
    return preds


def get_edits(src, other):
    edits = {}
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src, other).get_opcodes():
        if tag == "replace" and i2 - i1 == j2 - j1:
            edits.update({(i, i + 1): (other[j],) for i, j in zip(range(i1, i2), range(j1, j2))})
        elif tag != "equal":
            edits[(i1, i2)] = tuple(other[j1:j2])
    return edits


def score(name, rows, preds):
    n_gold = n_pred = detected = fixed = exact = unchanged = 0
    for r, pred in zip(rows, preds):
        src, tgt, pred = r["src"].split(), r["tgt"].split(), pred.split()
        gold, guess = get_edits(src, tgt), get_edits(src, pred)
        n_gold += len(gold)
        n_pred += len(guess)
        detected += len(gold.keys() & guess.keys())
        fixed += len(gold.items() & guess.items())
        exact += pred == tgt
        unchanged += src == tgt

    print(f"\n=== {name} ({len(rows)} câu) ===")
    for label, tp in [("Detection ", detected), ("Correction", fixed)]:
        p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
        print(f"{label}: Precision {p:.2%} | Recall {r:.2%} | F1 {2 * p * r / max(p + r, 1e-9):.2%}")
    print(f"Đúng cả câu: {exact / len(rows):.2%} (nếu không sửa gì: {unchanged / len(rows):.2%})")


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(CKPT)
    model = AutoModelForSeq2SeqLM.from_pretrained(CKPT).to(DEVICE).eval()

    if "demo" in sys.argv:
        while (text := input("\nNhập câu sai (q để thoát): ").strip()) != "q":
            norm = normalize_text(text)
            print("Đã sửa:", correct(model, tok, [norm], batch_size=1)[0])
    else:
        for name, path in [("TEST WIKI", "data/test.jsonl"), ("TEST VSEC", "data/test_vsec.jsonl")]:
            if os.path.exists(path):
                rows = load(path)
                score(name, rows, correct(model, tok, [r["src"] for r in rows]))
