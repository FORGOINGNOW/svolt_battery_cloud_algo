"""LOCO forecast experiment, no test cell in fitting or scaling."""

from pathlib import Path
import csv, json
import numpy as np
import torch
from torch import nn
from src.phm.life import life, reference_rul

ROOT = Path(__file__).resolve().parent
LOOK = 32
H = 10


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(LOOK, H)
        self.residual = nn.Linear(LOOK, H)

    def forward(self, x):
        padded = nn.functional.pad(x[:, None], (12, 12), mode="replicate")
        trend = nn.functional.avg_pool1d(padded, 25, stride=1).squeeze(1)
        return self.trend(trend) + self.residual(x - trend)


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.LSTM(1, 24, batch_first=True)
        self.out = nn.Linear(24, H)

    def forward(self, x):
        y, _ = self.net(x.unsqueeze(-1))
        return self.out(y[:, -1])


class PatchTST(nn.Module):
    """Univariate, supervised patch encoder with reversible window scaling."""

    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 16)
        self.position = nn.Parameter(torch.randn(1, 7, 16) * 0.02)
        self.encoder = nn.TransformerEncoderLayer(
            16, 4, dim_feedforward=32, dropout=0.1, activation="gelu", batch_first=True
        )
        self.head = nn.Linear(7 * 16, H)

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        sd = x.std(1, keepdim=True, unbiased=False).clamp_min(1e-5)
        tokens = ((x - mu) / sd).unfold(1, 8, 4)
        embedded = self.projection(tokens) + self.position
        return self.head(self.encoder(embedded).flatten(1)) * sd + mu


def windows(seq):
    return np.lib.stride_tricks.sliding_window_view(seq, LOOK + H).copy()


def experiment(series):
    torch.set_num_threads(1)
    torch.manual_seed(310)
    torch.use_deterministic_algorithms(True)
    result = {}
    errors = {}
    for cell, q in series.items():
        others = [key for key in series if key != cell]
        train = np.concatenate([windows(series[k]) for k in others])
        test = windows(q)
        center = train[:, :LOOK].mean()
        scale = train[:, :LOOK].std()
        X = torch.tensor((train - center) / scale, dtype=torch.float32)
        Z = torch.tensor((test[:, :LOOK] - center) / scale, dtype=torch.float32)
        preds = {"Persistence": np.repeat(test[:, LOOK - 1 : LOOK], H, axis=1)}
        for cls in [DLinear, LSTM, PatchTST]:
            # Preserve the two baseline runs when adding the Transformer.
            state = torch.random.get_rng_state()
            model = cls()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            model.train()
            for _ in range(100):
                optimizer.zero_grad()
                loss = nn.functional.mse_loss(model(X[:, :LOOK]), X[:, LOOK:])
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                preds[cls.__name__] = model(Z).numpy() * scale + center
            torch.save(
                dict(
                    weights=model.state_dict(),
                    mean=float(center),
                    scale=float(scale),
                    trained_on=others,
                ),
                ROOT / "data" / f"{cell}-{cls.__name__}.pt",
            )
            if cls is PatchTST:
                torch.random.set_rng_state(state)
        sm, rul, end = life(q)
        gaps = [
            abs(v - (end - i - 1))
            for i, v in enumerate(rul)
            if end and v is not None and i + 1 < end
        ]
        aligned = reference_rul(q, [series[k] for k in others])
        aligned_gaps = [
            abs(aligned[i] - (end - i - 1))
            for i, v in enumerate(rul)
            if end and v is not None and i + 1 < end
        ]
        row = dict(
            aligned_rul_mae=float(np.mean(aligned_gaps)) if aligned_gaps else None,
            training=others,
            n_windows=len(test),
            eol_cycle=end,
            rul_mae=float(np.mean(gaps)) if gaps else None,
            rul_count=len(gaps),
            models={},
        )
        for name, p in preds.items():
            err = p - test[:, LOOK:]
            errors.setdefault(name, []).append(err)
            row["models"][name] = dict(
                mae=float(abs(err).mean()),
                rmse=float(np.sqrt((err**2).mean())),
                h10_mae=float(abs(err[:, -1]).mean()),
            )
        result[cell] = row
    overall = {}
    for name, es in errors.items():
        err = np.concatenate(es)
        overall[name] = dict(
            mae=float(abs(err).mean()),
            rmse=float(np.sqrt((err**2).mean())),
            h10_mae=float(abs(err[:, -1]).mean()),
        )
    return dict(
        lookback=LOOK, horizon=H, epochs=100, seed=310, overall=overall, cells=result
    )


if __name__ == "__main__":
    with (ROOT / "data/cycles.csv").open() as f:
        rows = list(csv.DictReader(f))
    series = {
        k: np.array([float(r["capacity"]) for r in rows if r["cell"] == k])
        for k in sorted({r["cell"] for r in rows})
    }
    if len(series) != 4:
        raise ValueError("Expected all four NASA cells")
    stats = experiment(series)
    (ROOT / "reports/phm").mkdir(exist_ok=True, parents=True)
    (ROOT / "reports/phm/research.json").write_text(
        json.dumps(stats, indent=2, allow_nan=False) + "\n"
    )
    print(stats["overall"])
