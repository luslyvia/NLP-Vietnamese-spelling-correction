import itertools
import json
import unicodedata
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

TRAIN_FILES = ["data/train.jsonl", "data/finetune_vsec.jsonl"]
VOCAB_SIZE = 8000
OUT_PATH = "tokenizer.json"
SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]


def vietnamese_alphabet():
    tones = ["", "\u0301", "\u0300", "\u0309", "\u0303", "\u0323"]
    letters = set("abcdefghijklmnopqrstuvwxyzđ")
    for v, t in itertools.product("aăâeêioôơuưy", tones):
        letters.add(unicodedata.normalize("NFC", v + t))
    return sorted(letters | {c.upper() for c in letters} | set("0123456789"))


def read_texts(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                yield r["src"]
                yield r["tgt"]


tok = Tokenizer(models.BPE(unk_token="<unk>"))
tok.normalizer = normalizers.NFC()
tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    min_frequency=2,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=vietnamese_alphabet(),
)
tok.train_from_iterator(read_texts(TRAIN_FILES), trainer=trainer)
tok.save(OUT_PATH)
print(f"Đã lưu {OUT_PATH} | vocab_size = {tok.get_vocab_size()}")

for s in ["hôm nay tôi đi hocj ở trường", "danh sách 180 nghành nghề"]:
    print(s, "->", tok.encode(s).tokens)