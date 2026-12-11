"""
Train embedding skip-gram (word2vec) trên chính các token BPE của nhóm,
xuất ra ma trận [vocab_size, dim] xếp đúng thứ tự id của tokenizer -> nạp vào Transformer.

- Corpus = cả câu sai lẫn câu đúng của tập train: dạng sai ("hoc", "j") xuất hiện trong
  cùng ngữ cảnh với dạng đúng ("▁học") nên skip-gram sẽ đặt chúng gần nhau.
- dim PHẢI bằng --d_model của mô hình (mặc định 512).
- Token không có vector (token đặc biệt, token quá hiếm) được khởi tạo ngẫu nhiên; <pad> = 0.
- Ma trận được co giãn về cùng độ lớn với cách khởi tạo của mô hình (std = dim^-0.5), vì mô hình
  nhân embedding với sqrt(d_model); vector word2vec để nguyên thường quá lớn, làm train mất ổn định.

Chạy:
    pip install gensim
    python train_skipgram.py --train data/train.jsonl --tokenizer tokenizer.json --dim 512 --out embedding.npy
Sau đó:
    python train.py ... --init_embedding embedding.npy                       # E3: embedding tiếp tục được học
    python train.py ... --init_embedding embedding.npy --freeze_embedding    # E3': đóng băng embedding
"""
import argparse
import json

import numpy as np
from gensim.models import Word2Vec
from tokenizers import Tokenizer

PAD = 0


def read_token_sentences(path, tok):
    sents = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for text in (r["src"], r["tgt"]):
                sents.append(tok.encode(text).tokens)
    return sents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--window", type=int, default=5)
    ap.add_argument("--min_count", type=int, default=1)
    ap.add_argument("--negative", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="embedding.npy")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    sents = read_token_sentences(args.train, tok)
    print(f"Corpus: {len(sents)} câu, {sum(map(len, sents))} token")

    w2v = Word2Vec(sentences=sents, sg=1, vector_size=args.dim, window=args.window,
                   min_count=args.min_count, negative=args.negative, epochs=args.epochs,
                   workers=args.workers, seed=args.seed)

    vocab = tok.get_vocab()                               # token -> id
    rng = np.random.default_rng(args.seed)
    target_std = args.dim ** -0.5
    E = rng.normal(0.0, target_std, size=(tok.get_vocab_size(), args.dim)).astype(np.float32)

    found = [(i, t) for t, i in vocab.items() if t in w2v.wv]
    learned = np.stack([w2v.wv[t] for _, t in found])
    learned = learned / learned.std() * target_std         # co giãn về độ lớn của mô hình
    for (i, _), v in zip(found, learned):
        E[i] = v
    E[PAD] = 0.0

    np.save(args.out, E)
    w2v.save(args.out.replace(".npy", ".w2v"))            # giữ lại để phân tích (láng giềng, t-SNE)
    print(f"Đã lưu {args.out} {E.shape} | {len(found)}/{len(vocab)} token có vector skip-gram")

    for t in ["▁học", "▁trường", "▁xanh", "▁sẵn", "▁không"]:
        if t in w2v.wv:
            nb = [w for w, _ in w2v.wv.most_similar(t, topn=6)]
            print(f"  {t:10s} gần với: {nb}")


if __name__ == "__main__":
    main()
