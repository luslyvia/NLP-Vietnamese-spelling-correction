import json
from difflib import SequenceMatcher


def extract_edits(src_toks, other_toks):
    """Trích xuất tập các vị trí và cụm âm tiết đã thay đổi so với câu gốc."""
    edits = set()
    sm = SequenceMatcher(None, src_toks, other_toks)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace" and (i2 - i1) == (j2 - j1):
            for i, j in zip(range(i1, i2), range(j1, j2)):
                edits.add((i, i + 1, (other_toks[j],)))
        else:
            edits.add((i1, i2, tuple(other_toks[j1:j2])))
    return edits


def eval_file(path, name):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    n_gold, n_pred, tp_det, tp_cor, exact = 0, 0, 0, 0, 0
    for r in rows:
        src, tgt, pred = r["src"].split(), r["tgt"].split(), r["pred"].split()
        if pred == tgt:
            exact += 1

        gold_edits = extract_edits(src, tgt)
        pred_edits = extract_edits(src, pred)

        gold_spans = {(i1, i2) for i1, i2, _ in gold_edits}
        pred_spans = {(i1, i2) for i1, i2, _ in pred_edits}

        n_gold += len(gold_edits)
        n_pred += len(pred_edits)
        tp_det += len(gold_spans & pred_spans)
        tp_cor += len(gold_edits & pred_edits)

    dp = tp_det / max(n_pred, 1)
    dr = tp_det / max(n_gold, 1)
    df1 = 2 * dp * dr / max(dp + dr, 1e-9)

    cp = tp_cor / max(n_pred, 1)
    cr = tp_cor / max(n_gold, 1)
    cf1 = 2 * cp * cr / max(cp + cr, 1e-9)

    print(f"\n=== KẾT QUẢ TRÊN {name} ({len(rows)} câu) ===")
    print(f"Detection  -> Precision: {dp:.2%} | Recall: {dr:.2%} | F1: {df1:.2%}")
    print(f"Correction -> Precision: {cp:.2%} | Recall: {cr:.2%} | F1: {cf1:.2%}")
    print(f"Exact Match cả câu: {exact / max(len(rows), 1):.2%}")


if __name__ == "__main__":
    eval_file("pred_wiki.jsonl", "TẬP TEST WIKI")
    eval_file("pred_vsec.jsonl", "TẬP TEST VSEC (30% LỖI THỰC TẾ)")