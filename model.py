"""Transformer Encoder-Decoder: đọc câu sai, sinh ra câu đúng từng token một."""
import math

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2


class PositionalEncoding(nn.Module):
    """Attention không biết thứ tự từ -> cộng thêm vector sin/cos theo vị trí."""

    def __init__(self, d_model, max_len=1024):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):                       # x: [batch, độ dài, d_model]
        return x + self.pe[:, :x.size(1)]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, num_layers=3, dim_ff=1024, dropout=0.1, pretrained_emb=None):
        super().__init__()
        self.scale = math.sqrt(d_model)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        if pretrained_emb is not None:
            emb = torch.as_tensor(pretrained_emb, dtype=torch.float32)
            assert emb.shape == (vocab_size, d_model), f"Sai kích thước embedding: {emb.shape} != {(vocab_size, d_model)}"
            with torch.no_grad():
                self.embed.weight.copy_(emb)
                self.embed.weight[PAD].zero_()
        self.pos = PositionalEncoding(d_model)
        self.dropout = nn.Dropout(dropout)
        self.transformer = nn.Transformer(
            d_model, nhead, num_layers, num_layers, dim_ff, dropout,
            batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight     # dùng chung ma trận embedding

    def _embed(self, ids):
        return self.dropout(self.pos(self.embed(ids) * self.scale))

    def encode(self, src):
        return self.transformer.encoder(self._embed(src), src_key_padding_mask=src == PAD)

    def decode(self, tgt, memory, src):
        L = tgt.size(1)                         # mask che các token "tương lai"
        causal = torch.ones(L, L, dtype=torch.bool, device=tgt.device).triu(1)
        h = self.transformer.decoder(
            self._embed(tgt), memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt == PAD, memory_key_padding_mask=src == PAD)
        return self.out(h)                      # điểm số của từng token trong từ điển

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)

    @torch.no_grad()
    def generate(self, src, max_len=200):
        """Greedy decoding: mỗi bước chọn token có điểm cao nhất, dừng khi gặp </s>."""
        memory = self.encode(src)
        ys = torch.full((src.size(0), 1), BOS, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, PAD)    # câu đã xong thì chỉ đệm thêm
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            done |= nxt == EOS
            if done.all():
                break
        return ys