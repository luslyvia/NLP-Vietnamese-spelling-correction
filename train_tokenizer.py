"""
Train BPE tokenizer (subword) từ đầu, theo bài VSEC (mục 3.4).

- Train CHỈ trên tập train (cả câu sai lẫn câu đúng), để tokenizer quen với dạng viết sai
  và không "nhìn trộm" tập test.
- Dùng Metaspace: khoảng trắng được đánh dấu bằng "▁" -> decode ngược ra text chính xác,
  kể cả khi mô hình cần tách/gộp âm tiết.
- Token đặc biệt: <pad>=0, <s>=1, </s>=2, <unk>=3

Chạy:
    pip install tokenizers
    python train_tokenizer.py --train data/train.jsonl --vocab_size 8000 --out tokenizer.json

Gợi ý vocab_size: VSEC dùng 30.000 cho 5 triệu câu. Với bộ VSEC (~7.500 câu train) nên để
khoảng 4.000-8.000; khi có dữ liệu tự crawl lớn thì tăng lên 16.000-30.000.
"""
import argparse
import itertools
import json
import unicodedata

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]


def vietnamese_alphabet():
    """Mọi chữ cái tiếng Việt (có/không dấu), để tokenizer không bao giờ gặp ký tự lạ."""
    tones = ["", "\u0301", "\u0300", "\u0309", "\u0303", "\u0323"]
    vowels = "aăâeêioôơuưy"
    letters = set("abcdefghijklmnopqrstuvwxyzđ")
    for v, t in itertools.product(vowels, tones):
        letters.add(unicodedata.normalize("NFC", v + t))
    letters |= {c.upper() for c in letters}
    return sorted(letters | set("0123456789"))


def build_tokenizer():
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")
    return tok


def read_texts(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            yield r["src"]
            yield r["tgt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--vocab_size", type=int, default=8000)
    ap.add_argument("--min_frequency", type=int, default=2)
    ap.add_argument("--out", default="tokenizer.json")
    ap.add_argument("--check", default=None, help="File jsonl để kiểm tra encode/decode (vd: data/val.jsonl)")
    args = ap.parse_args()

    tok = build_tokenizer()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=vietnamese_alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(read_texts(args.train), trainer=trainer)
    tok.save(args.out)

    for i, t in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(t) == i, f"{t} phải có id {i}"
    print(f"Đã lưu {args.out}, kích thước vocab = {tok.get_vocab_size()}")

    for s in ["hôm nay tôi đi hocj ở trường", "danh sách 180 nghành nghề hiện nay"]:
        enc = tok.encode(s)
        print(f"{s!r}\n  -> {enc.tokens}\n  -> decode: {tok.decode(enc.ids)!r}")

    if args.check:
        texts = list(read_texts(args.check))
        ok = sum(tok.decode(tok.encode(t).ids) == t for t in texts)
        n_tok = sum(len(tok.encode(t).ids) for t in texts)
        n_syl = sum(len(t.split()) for t in texts)
        unk = sum(tok.encode(t).ids.count(3) for t in texts)
        print(f"Kiểm tra trên {args.check}: decode(encode(x)) == x cho {ok}/{len(texts)} câu | "
              f"{n_tok / n_syl:.2f} token/âm tiết | {unk} token <unk>")


if __name__ == "__main__":
    main()
