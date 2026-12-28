import numpy as np
import torch
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

from .dataset import CAT, FIELDS, NUM


def encode(d, prep=None):
    n = d[NUM].astype(float)
    c = d[CAT].astype("string").fillna("Unknown")
    if prep is None:
        tr = d.split == "train"
        med = n[tr].median().fillna(0)
        scaler = StandardScaler().fit(n[tr].fillna(med))
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(c[tr])
        prep = (med, scaler, encoder)
    med, scaler, encoder = prep
    a = np.column_stack(
        [scaler.transform(n.fillna(med)), encoder.transform(c), d[FIELDS].isna()]
    )
    return torch.tensor(a, dtype=torch.float32), prep


class Head(nn.Module):
    def __init__(self, i, c, k, mode):
        super().__init__()
        self.mode = mode

        def branch(dim):
            return nn.Sequential(
                nn.Linear(dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.25)
            )

        if mode != "clinical":
            self.image = branch(i)
        if mode != "image":
            self.clinical = branch(c)
        if mode == "attention":
            self.attn = nn.MultiheadAttention(96, 4, batch_first=True)
        if mode in ("gate", "missing", "quality"):
            self.gate = nn.Linear(194, 96)
        self.output = nn.Linear(192 if mode == "concat" else 96, k)

    def forward(self, x, c, q):
        if self.mode == "image":
            return self.output(self.image(x))
        avail = (1 - c[:, -len(FIELDS) :].mean(dim=1, keepdim=True)).clamp(0, 1)
        if self.training and self.mode in ("missing", "quality"):
            avail = avail * (torch.rand_like(avail) > 0.2)
        b = self.clinical(c) * (avail > 0)
        if self.mode == "clinical":
            return self.output(b)
        a = self.image(x)
        if self.mode == "concat":
            z = torch.cat([a, b], 1)
        elif self.mode == "attention":
            kv = torch.stack([a, b], 1)
            z = (
                a
                + self.attn(
                    a[:, None],
                    kv,
                    kv,
                    key_padding_mask=torch.cat([avail < 0, avail == 0], 1),
                )[0][:, 0]
            )
        else:
            quality = q if self.mode == "quality" else torch.ones_like(q)
            weight = torch.sigmoid(self.gate(torch.cat([a, b, avail, quality], 1))) * (
                avail > 0
            )
            z = a + weight * (b - a)
        return self.output(z)
