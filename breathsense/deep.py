"""Attentive deep model (requires PyTorch): 1-D CNN (spatial patterns) ->
multi-head self-attention (informative segments) -> BiLSTM (temporal dynamics).
Its embeddings can be fed to the PNN-hybrid stage via `train.py --deep`."""
import numpy as np
import torch
import torch.nn as nn


class AttentiveCRNN(nn.Module):
    def __init__(self, n_feat, n_classes, emb=64, heads=4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_feat, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2))
        self.attn = nn.MultiheadAttention(128, heads, batch_first=True)
        self.norm = nn.LayerNorm(128)
        self.lstm = nn.LSTM(128, emb, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(2 * emb, n_classes)

    def embed(self, x):  # x: (B, T, F)
        h = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        a, _ = self.attn(h, h, h)
        h = self.norm(h + a)
        o, _ = self.lstm(h)
        return o.mean(dim=1)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))


def train_deep(S, y, n_classes, epochs=30, lr=1e-3, bs=32, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mu, sd = S.mean((0, 1), keepdims=True), S.std((0, 1), keepdims=True) + 1e-6
    model = AttentiveCRNN(S.shape[2], n_classes).to(device)
    model.mu, model.sd = mu, sd
    X = torch.tensor((S - mu) / sd, dtype=torch.float32); Y = torch.tensor(y)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(X)); tot = 0
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(X[b].to(device)), Y[b].to(device))
            loss.backward(); opt.step(); tot += loss.item() * len(b)
        if (ep + 1) % 5 == 0:
            print(f"  deep epoch {ep+1}/{epochs} loss {tot/len(X):.4f}")
    return model.eval()


@torch.no_grad()
def embed(model, S):
    dev = next(model.parameters()).device
    X = torch.tensor((S - model.mu) / model.sd, dtype=torch.float32).to(dev)
    return torch.cat([model.embed(X[i:i + 64]) for i in range(0, len(X), 64)]).cpu().numpy()


def export_edge(model, path_prefix="models/attentive_crnn", T=200, n_feat=44):
    """Dynamic int8 quantisation (LSTM/Linear) + ONNX export for mobile runtimes."""
    model = model.cpu().eval()
    q = torch.quantization.quantize_dynamic(model, {nn.LSTM, nn.Linear}, dtype=torch.qint8)
    torch.save(q.state_dict(), path_prefix + "_int8.pt")
    torch.onnx.export(model, torch.randn(1, T, n_feat), path_prefix + ".onnx",
                      input_names=["features"], output_names=["logits"], dynamic_axes={"features": {0: "batch"}})
