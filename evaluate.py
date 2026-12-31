"""Bước 4: chấm điểm trên train/test.
- Chạy chấm điểm (có Stage 1):      python evaluate.py
- Chạy chấm điểm (không Stage 1):   python evaluate.py --raw
- Gõ thử từng câu:                  python evaluate.py demo
"""
import sys
from difflib import SequenceMatcher

import torch
from tokenizers import Tokenizer

from data import load, normalize_text
from model import EOS, Seq2SeqTransformer
from stage1_underthesea import UndertheseaStage1, build_vocabulary, extract_syllables_from_text
from train import DEVICE, MAX_LEN, pad

def find_flagged_indices(text, stage1):
    """Trả về tập vị trí (theo text.split()) của các từ nghi sai, đã bỏ qua tên riêng/số."""
    masked_text, _ = stage1.mask_entities(text, use_ner=True)
    masked_toks, flagged_raw = stage1.detect_potential_errors(masked_text, use_pos_ner=False)

    flagged_syls = {
        syl
        for idx in flagged_raw
        for syl in extract_syllables_from_text(masked_toks[idx])
        if syl not in stage1.vocab
    }
    if not flagged_syls:
        return set()

    return {
        i for i, tok in enumerate(text.split())
        if any(syl in flagged_syls for syl in extract_syllables_from_text(tok))
    }

def _generate_batch(model, tok, texts):
    """Chạy Transformer theo batch 64 câu như cũ."""
    preds = []
    for i in range(0, len(texts), 64):
        src = pad([tok.encode(t).ids[:MAX_LEN - 1] + [EOS] for t in texts[i:i + 64]])
        out = model.generate(src.to(DEVICE), MAX_LEN)
        preds += tok.decode_batch(out.tolist())        # tự bỏ <s>, </s>, <pad>
    return preds

def correct(model, tok, texts, stage1=None):
    if stage1 is None:
        return _generate_batch(model, tok, texts)

    # 1. Stage 1: lọc ra những câu thực sự có từ nghi sai
    flagged_list = [find_flagged_indices(t, stage1) for t in texts]
    need_fix_idx = [i for i, f in enumerate(flagged_list) if f]

    preds = list(texts)                                # câu không có lỗi -> giữ nguyên
    if not need_fix_idx:
        return preds

    # 2. Stage 2: chỉ đưa những câu có lỗi vào Transformer
    raw_preds = _generate_batch(model, tok, [texts[i] for i in need_fix_idx])

    # 3. Khóa chống sửa nhầm: chỉ giữ chữ model sửa ở đúng vị trí bị gắn cờ
    for idx, pred_raw in zip(need_fix_idx, raw_preds):
        src_toks = texts[idx].split()
        pred_toks = pred_raw.split()
        if len(src_toks) == len(pred_toks):
            flagged = flagged_list[idx]
            pred_toks = [p if i in flagged else s for i, (s, p) in enumerate(zip(src_toks, pred_toks))]
            preds[idx] = " ".join(pred_toks)
        else:
            preds[idx] = pred_raw

    return preds

def get_edits(src, other):
    """{vị trí trong câu gốc: âm tiết thay vào}"""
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
        detected += len(gold.keys() & guess.keys())     # tìm đúng chỗ sai
        fixed += len(gold.items() & guess.items())      # đúng chỗ và sửa đúng
        exact += pred == tgt
        unchanged += src == tgt

    print(f"\n=== {name} ({len(rows)} câu) ===")
    for label, tp in [("Detection ", detected), ("Correction", fixed)]:
        p, r = tp / max(n_pred, 1), tp / max(n_gold, 1)
        print(f"{label}: Precision {p:.2%} | Recall {r:.2%} | F1 {2 * p * r / max(p + r, 1e-9):.2%}")
    print(f"Đúng cả câu: {exact / len(rows):.2%} (nếu không sửa gì: {unchanged / len(rows):.2%})")

if __name__ == "__main__":
    tok = Tokenizer.from_file("tokenizer.json")
    model = Seq2SeqTransformer(tok.get_vocab_size())
    model.load_state_dict(torch.load("ckpt/best.pt", map_location="cpu")["model"])
    model.to(DEVICE).eval()

    stage1 = None
    if "--raw" not in sys.argv:
        train_rows = load("data/train.jsonl") + load("data/finetune_vsec.jsonl")
        vocab, src_info = build_vocabulary(extra_texts=(r["tgt"] for r in train_rows))
        stage1 = UndertheseaStage1(vocab)
        print(f"Stage 1 đã nạp {len(vocab)} âm tiết ({src_info})")

    if "demo" in sys.argv:
        while (text := input("\nNhập câu sai (q để thoát): ").strip()) != "q":
            norm = normalize_text(text)
            if stage1 is not None:
                flagged = sorted(find_flagged_indices(norm, stage1))
                toks = norm.split()
                print(f"Phát hiện {len(flagged)} lỗi:", [(i, toks[i]) for i in flagged])
            print("Đã sửa:", correct(model, tok, [norm], stage1)[0])
    else:
        for name, rows in [("TRAIN (tối đa 2000 câu)", load("data/train.jsonl")[:2000]),
                           ("TEST WIKI", load("data/test.jsonl")),
                           ("TEST VSEC", load("data/test_vsec.jsonl"))]:
            score(name, rows, correct(model, tok, [r["src"] for r in rows], stage1))