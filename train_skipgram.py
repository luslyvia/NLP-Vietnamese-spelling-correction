import json
import numpy as np
from gensim.models import Word2Vec
from tokenizers import Tokenizer

TRAIN_FILES = ["data/train.jsonl", "data/finetune_vsec.jsonl"]
TOKENIZER_PATH = "tokenizer.json"
OUT_PATH = "embedding.npy"
DIM = 256  # Phải bằng D_MODEL trong train.py
SEED = 42
PAD = 0

tok = Tokenizer.from_file(TOKENIZER_PATH)

sents = []
for path in TRAIN_FILES:
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            sents.append(tok.encode(r["src"]).tokens)
            sents.append(tok.encode(r["tgt"]).tokens)

print(f"Corpus: {len(sents)} câu, {sum(map(len, sents))} token")

w2v = Word2Vec(
    sentences=sents, sg=1, vector_size=DIM, window=5,
    min_count=1, negative=5, epochs=10, workers=4, seed=SEED
)

vocab = tok.get_vocab()
rng = np.random.default_rng(SEED)
target_std = DIM ** -0.5
E = rng.normal(0.0, target_std, size=(tok.get_vocab_size(), DIM)).astype(np.float32)

found = [(i, t) for t, i in vocab.items() if t in w2v.wv]
learned = np.stack([w2v.wv[t] for _, t in found])
learned = learned / learned.std() * target_std
for (i, _), v in zip(found, learned):
    E[i] = v
E[PAD] = 0.0

np.save(OUT_PATH, E)
print(f"Đã lưu {OUT_PATH} {E.shape} | {len(found)}/{len(vocab)} token có vector")

# In từ láng giềng để chụp đưa vào báo cáo
for t in ["▁học", "▁trường", "▁xanh", "▁không"]:
    if t in w2v.wv:
        print(f"  {t:10s} gần với: {[w for w, _ in w2v.wv.most_similar(t, topn=5)]}")