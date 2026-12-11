"""
Dataset + DataLoader: biến cặp (câu sai, câu đúng) thành tensor cho Transformer seq2seq.

Với mỗi cặp:
    src     = token(câu sai)  + </s>          -> đầu vào encoder
    tgt_in  = <s> + token(câu đúng)           -> đầu vào decoder (teacher forcing)
    tgt_out = token(câu đúng) + </s>          -> nhãn để tính loss

Ví dụ:
    src     : ▁hôm ▁nay ▁đi ▁hoc j </s>
    tgt_in  : <s> ▁hôm ▁nay ▁đi ▁học
    tgt_out : ▁hôm ▁nay ▁đi ▁học </s>

Mỗi batch trả về:
    src_ids       [B, S]  token id câu sai, đã pad
    src_pad_mask  [B, S]  True ở vị trí <pad>  (đúng quy ước key_padding_mask của nn.Transformer)
    tgt_in        [B, T]
    tgt_out       [B, T]  vị trí <pad> có id 0 -> dùng CrossEntropyLoss(ignore_index=0)
    tgt_pad_mask  [B, T]

Thử nhanh:
    python dataset.py --data data/train.jsonl --tokenizer tokenizer.json
"""
import argparse
import json

import torch
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, Dataset

PAD, BOS, EOS, UNK = 0, 1, 2, 3


def encode_pair(tok, src, tgt):
    s = tok.encode(src).ids + [EOS]
    t = tok.encode(tgt).ids
    return s, [BOS] + t, t + [EOS]


def pad(seqs, value=PAD):
    width = max(len(s) for s in seqs)
    return [s + [value] * (width - len(s)) for s in seqs]


class SpellDataset(Dataset):
    def __init__(self, path, tokenizer, max_len=200):
        self.items, skipped = [], 0
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                s, t_in, t_out = encode_pair(tokenizer, r["src"], r["tgt"])
                # Bỏ câu quá dài thay vì cắt: cắt câu sai và câu đúng ở 2 chỗ khác nhau
                # sẽ tạo ra cặp dữ liệu sai lệch.
                if len(s) > max_len or len(t_out) > max_len:
                    skipped += 1
                    continue
                self.items.append((s, t_in, t_out))
        print(f"{path}: {len(self.items)} cặp, bỏ {skipped} cặp dài hơn {max_len} token")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    src, tgt_in, tgt_out = zip(*batch)
    src = torch.tensor(pad(list(src)), dtype=torch.long)
    tgt_in = torch.tensor(pad(list(tgt_in)), dtype=torch.long)
    tgt_out = torch.tensor(pad(list(tgt_out)), dtype=torch.long)
    return {
        "src_ids": src,
        "src_pad_mask": src == PAD,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "tgt_pad_mask": tgt_in == PAD,
    }


def make_loader(path, tokenizer, batch_size=32, max_len=200, shuffle=True):
    ds = SpellDataset(path, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    loader = make_loader(args.data, tok, batch_size=args.batch_size, shuffle=False)
    batch = next(iter(loader))
    for k, v in batch.items():
        print(f"{k:13s} {tuple(v.shape)}")
    print("\nCâu đầu tiên trong batch:")
    print("  src    :", [tok.id_to_token(i) for i in batch["src_ids"][0].tolist()])
    print("  tgt_in :", [tok.id_to_token(i) for i in batch["tgt_in"][0].tolist()])
    print("  tgt_out:", [tok.id_to_token(i) for i in batch["tgt_out"][0].tolist()])
