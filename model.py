"""
Mô hình Transformer seq2seq train từ đầu (không dùng trọng số pretrain), theo bài VSEC (mục 3.5).

    câu sai  -> [Embedding + Positional Encoding] -> [Encoder x L] -> memory
    <s> + câu đúng (đã sinh) -> [Embedding + PE] -> [Decoder x L] (nhìn memory) -> [Linear] -> xác suất token kế tiếp

Cấu hình mặc định lấy theo bảng 3 của VSEC: d_model 512, 8 heads, 3 lớp encoder/decoder, dropout 0.1.
Hai lựa chọn nhỏ khác bài gốc (giúp train từ đầu ổn định hơn):
  - Pre-LayerNorm (norm_first=True)
  - Weight tying: encoder, decoder và lớp output dùng chung 1 ma trận embedding (cùng 1 tokenizer)
"""
import math
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")

PAD, BOS, EOS = 0, 1, 2


class PositionalEncoding(nn.Module):
    """Mã hóa vị trí dạng sin/cos (Vaswani et al., 2017)."""

    def __init__(self, d_model, dropout=0.1, max_len=1024):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))     # [1, max_len, d_model]
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                                # x: [B, L, d_model]
        return self.dropout(x + self.pe[:, : x.size(1)])


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=3,
                 dim_ff=2048, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, mean=0.0, std=d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        self.pos = PositionalEncoding(d_model, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_layers, num_decoder_layers=num_layers,
            dim_feedforward=dim_ff, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight              # weight tying

    # ---------- các khối cơ bản ----------
    def _embed(self, ids):
        return self.pos(self.embed(ids) * math.sqrt(self.d_model))

    def encode(self, src_ids, src_pad_mask):
        return self.transformer.encoder(self._embed(src_ids), src_key_padding_mask=src_pad_mask)

    def decode(self, tgt_in, memory, src_pad_mask, tgt_pad_mask=None):
        T = tgt_in.size(1)
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.transformer.decoder(
            self._embed(tgt_in), memory,
            tgt_mask=causal,                     # không cho nhìn token tương lai
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_pad_mask,
        )
        return self.out(h)                       # [B, T, vocab]

    def forward(self, src_ids, src_pad_mask, tgt_in, tgt_pad_mask):
        memory = self.encode(src_ids, src_pad_mask)
        return self.decode(tgt_in, memory, src_pad_mask, tgt_pad_mask)

    # ---------- sinh câu (greedy) ----------
    @torch.no_grad()
    def greedy_decode(self, src_ids, src_pad_mask, max_len=200):
        """Sinh từng token, mỗi bước chọn token xác suất cao nhất, dừng khi gặp </s>."""
        memory = self.encode(src_ids, src_pad_mask)
        B = src_ids.size(0)
        ys = torch.full((B, 1), BOS, dtype=torch.long, device=src_ids.device)
        finished = torch.zeros(B, dtype=torch.bool, device=src_ids.device)
        for _ in range(max_len):
            logits = self.decode(ys, memory, src_pad_mask)[:, -1]
            nxt = logits.argmax(-1)
            nxt = torch.where(finished, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished |= nxt == EOS
            if finished.all():
                break
        return ys[:, 1:]                          # bỏ <s>

    # ---------- dùng embedding tự train (skip-gram) ----------
    def load_embedding(self, npy_path, freeze=False):
        """Nạp ma trận [vocab_size, d_model] (xếp theo id của tokenizer) làm giá trị khởi đầu."""
        w = torch.tensor(np.load(npy_path), dtype=self.embed.weight.dtype)
        if w.shape != self.embed.weight.shape:
            raise ValueError(f"Kích thước embedding {tuple(w.shape)} khác mô hình "
                             f"{tuple(self.embed.weight.shape)}")
        with torch.no_grad():
            self.embed.weight.copy_(w)
            self.embed.weight[PAD].zero_()
        self.embed.weight.requires_grad = not freeze


def ids_to_list(ids):
    """Cắt dãy id tại </s> đầu tiên và bỏ <pad>/<s>."""
    out = []
    for i in ids:
        if i == EOS:
            break
        if i not in (PAD, BOS):
            out.append(i)
    return out
