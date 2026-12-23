"""Bước 2: tự xây tokenizer (BPE) và embedding (Word2Vec skip-gram) từ tập train."""
import itertools
import unicodedata

import numpy as np
from gensim.models import Word2Vec
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, normalizers, trainers

from data import TONES, load

DIM = 256

rows = load("data/train.jsonl") + load("data/finetune_vsec.jsonl")
texts = [r[key] for r in rows for key in ("src", "tgt")]

# ---- 1. BPE: cắt câu thành các mảnh từ (subword) ----
letters = set("abcdefghijklmnopqrstuvwxyzđ") | {
    unicodedata.normalize("NFC", v + t)
    for v, t in itertools.product("aăâeêioôơuưy", ["", *TONES])}

tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Metaspace()     # "▁" đánh dấu đầu âm tiết
tok.decoder = decoders.Metaspace()
tok.train_from_iterator(texts, trainers.BpeTrainer(
    vocab_size=8000, min_frequency=2,
    special_tokens=["<pad>", "<s>", "</s>", "<unk>"],   # id 0, 1, 2, 3
    initial_alphabet=sorted(letters | {c.upper() for c in letters} | set("0123456789"))))
tok.save("tokenizer.json")

# ---- 2. Skip-gram: token xuất hiện trong ngữ cảnh giống nhau -> vector gần nhau ----
sentences = [tok.encode(t).tokens for t in texts]
w2v = Word2Vec(sentences, sg=1, vector_size=DIM, window=5, min_count=1,
               negative=5, epochs=10, workers=4, seed=42)

# ---- 3. Xếp vector theo id của tokenizer (token không có vector thì để ngẫu nhiên) ----
std = DIM ** -0.5
E = np.random.default_rng(42).normal(0, std, (tok.get_vocab_size(), DIM)).astype(np.float32)
found = {i: w2v.wv[t] for t, i in tok.get_vocab().items() if t in w2v.wv}
scale = std / np.stack(list(found.values())).std()      # đưa về cùng độ lớn
for i, vector in found.items():
    E[i] = vector * scale
E[0] = 0                                                # <pad>
np.save("embedding.npy", E)

for t in ["▁học", "▁trường", "▁không"]:                 # chụp đưa vào báo cáo
    if t in w2v.wv:
        print(t, "gần với:", [w for w, _ in w2v.wv.most_similar(t, topn=5)])
