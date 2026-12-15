import json
import torch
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
    def __init__(self, paths, tokenizer, max_len=200):
        if isinstance(paths, str):
            paths = [paths]
        self.items, skipped = [], 0
        for path in paths:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    s, t_in, t_out = encode_pair(tokenizer, r["src"], r["tgt"])
                    if len(s) > max_len or len(t_out) > max_len:
                        skipped += 1
                        continue
                    self.items.append((s, t_in, t_out))
        print(f"Nạp {len(self.items)} cặp câu (bỏ {skipped} câu dài > {max_len} token)")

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


def make_loader(paths, tokenizer, batch_size=32, max_len=200, shuffle=True):
    ds = SpellDataset(paths, tokenizer, max_len)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)