"""Conditional VAE for small numeric tables, e.g. RR-9 phenotypes conditioned on experimental group.

Model: ``p(x | c) = ∫ N(x; decoder(z, c), diag σ²) N(z; 0, I) dz`` with an encoder ``q(z | x, mask, c)``.

Two choices aimed at imputed training data:

* **Mask-aware loss.** ``fit`` takes a boolean ``observed`` frame. Measured cells get weight 1 in the
  reconstruction loss and imputed cells get ``imputed_weight``, so the model leans on real
  measurements. The mask is also an encoder input.
* **Per-feature observation noise σ.** ``sample`` draws ``decoder(z, c) + σ·ε`` rather than the decoder
  mean. Without this, synthetic data is systematically less variable than real data.

Training is counted in gradient steps (not epochs), so a table stacked from 10 imputation draws gets
the same optimisation budget as a single imputed table. With ~80 mice the CVAE memorises quickly:
synthetic data comes out too narrow and intervals under-cover. ``early_stopping=True`` therefore holds out
``val_frac`` of the *mice* and tracks the validation ELBO on their measured cells. It then refits on
all mice for the best step count (``best_n_steps_``). Rows sharing an index label (one mouse's
imputation draws) always land on the same side of that split.

``log_dir`` writes TensorBoard curves: training loss, reconstruction and KL every 10 steps. The
early-stopping pass (``<log_dir>/early_stopping``) also gets the validation ELBO, and the refit goes
to ``<log_dir>/final``. View them with ``tensorboard --logdir <parent dir>``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


class _CVAENet(nn.Module):
    def __init__(self, n_features: int, n_conditions: int, latent_dim: int, hidden: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(2 * n_features + n_conditions, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.to_mu = nn.Linear(hidden, latent_dim)
        self.to_logvar = nn.Linear(hidden, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + n_conditions, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, n_features),
        )
        self.log_sigma = nn.Parameter(torch.zeros(n_features))

    def forward(self, x, mask, c):
        h = self.encoder(torch.cat([x, mask, c], dim=1))
        mu, logvar = self.to_mu(h), self.to_logvar(h)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(torch.cat([z, c], dim=1)), mu, logvar

    def decode_sample(self, z, c):
        mean = self.decoder(torch.cat([z, c], dim=1))
        return mean + torch.randn_like(mean) * torch.exp(self.log_sigma)


class TabularCVAE:
    """Conditional VAE ``p(features | condition)`` with an sklearn-like interface.

    >>> cvae = TabularCVAE().fit(X_imputed, groups, observed=X_raw.notna())
    >>> synthetic = cvae.sample(["F"] * 100 + ["GC"] * 100)
    """

    def __init__(
        self,
        latent_dim: int = 4,
        hidden: int = 64,
        dropout: float = 0.1,
        n_steps: int = 3000,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        beta: float = 1.0,
        kl_warmup_frac: float = 0.3,
        imputed_weight: float = 0.5,
        early_stopping: bool = True,
        val_frac: float = 0.2,
        eval_every: int = 25,
        random_state: int = 0,
        device: str = "cpu",
        log_dir: str | None = None,
    ):
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.dropout = dropout
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.beta = beta
        self.kl_warmup_frac = kl_warmup_frac
        self.imputed_weight = imputed_weight
        self.early_stopping = early_stopping
        self.val_frac = val_frac
        self.eval_every = eval_every
        self.random_state = random_state
        self.device = device
        self.log_dir = log_dir

    def _writer(self, run: str):
        if self.log_dir is None:
            return None
        from torch.utils.tensorboard import SummaryWriter

        return SummaryWriter(log_dir=f"{self.log_dir}/{run}")

    def _onehot(self, conditions: Sequence) -> torch.Tensor:
        idx = [self.levels_.index(c) for c in conditions]
        return torch.nn.functional.one_hot(torch.tensor(idx), len(self.levels_)).float().to(self.device)

    def fit(self, X: pd.DataFrame, conditions: pd.Series, observed: pd.DataFrame | None = None) -> TabularCVAE:
        """Fit on a complete table ``X`` (no NaNs). ``observed`` marks measured (vs imputed) cells.

        ``X``'s index identifies mice. Repeated labels (stacked imputation draws of one mouse) stay
        together in the early-stopping split.
        """
        if X.isna().any().any():
            raise ValueError("TabularCVAE.fit needs a complete table; impute first.")
        observed = pd.DataFrame(True, index=X.index, columns=X.columns) if observed is None else observed

        self.columns_ = list(X.columns)
        cond = pd.Series(np.asarray(conditions), index=X.index).astype(str)
        self.condition_name_ = getattr(conditions, "name", None) or "condition"
        self.levels_ = sorted(cond.unique())
        # standardise with statistics of the measured values only
        measured = X.where(observed)
        self.mean_ = measured.mean().fillna(X.mean())
        self.scale_ = measured.std().fillna(X.std()).replace(0, 1.0).fillna(1.0)

        x = torch.tensor(((X - self.mean_) / self.scale_).to_numpy(dtype=np.float32), device=self.device)
        m = torch.tensor(observed.to_numpy(dtype=np.float32), device=self.device)
        w = m + (1 - m) * self.imputed_weight
        c = self._onehot(cond)

        self.best_n_steps_ = self.n_steps
        self.validation_curve_ = []
        if self.early_stopping:
            mice = pd.unique(X.index)
            rng = np.random.default_rng(self.random_state)
            val_mice = rng.choice(mice, size=max(1, round(self.val_frac * len(mice))), replace=False)
            is_val = torch.as_tensor(np.isin(X.index, val_mice), device=self.device)
            tr = ~is_val
            self.validation_curve_ = self._train(x[tr], m[tr], w[tr], c[tr], self.n_steps,
                                                 val=(x[is_val], m[is_val], c[is_val]), run="early_stopping")
            self.best_n_steps_ = min(self.validation_curve_, key=lambda step_loss: step_loss[1])[0]
        self._train(x, m, w, c, self.best_n_steps_, run="final")
        return self

    def _train(self, x, m, w, c, n_steps: int, val=None, run: str = "final") -> list[tuple[int, float]]:
        """Fresh network trained for ``n_steps``; returns (step, validation loss) pairs if ``val`` given."""
        writer = self._writer(run)
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        self.net_ = _CVAENet(x.shape[1], c.shape[1], self.latent_dim, self.hidden, self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        # warm-up is relative to the max budget, so a refit for best_n_steps_ follows the same schedule
        warmup = max(1, int(self.kl_warmup_frac * self.n_steps))
        curve = []
        for step in range(1, n_steps + 1):
            self.net_.train()
            batch = torch.as_tensor(rng.choice(len(x), size=min(self.batch_size, len(x)), replace=False),
                                    device=self.device)
            recon, mu, logvar = self.net_(x[batch], m[batch], c[batch])
            log_sigma = self.net_.log_sigma
            nll = 0.5 * ((x[batch] - recon) / torch.exp(log_sigma)) ** 2 + log_sigma
            recon_loss = (w[batch] * nll).sum(dim=1).mean()
            kl = (-0.5 * (1 + logvar - mu**2 - logvar.exp())).sum(dim=1).mean()
            loss = recon_loss + self.beta * min(1.0, step / warmup) * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            if writer is not None and step % 10 == 0:
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/reconstruction", recon_loss.item(), step)
                writer.add_scalar("train/kl", kl.item(), step)
            if val is not None and step % self.eval_every == 0:
                curve.append((step, self._validation_loss(*val)))
                if writer is not None:
                    writer.add_scalar("validation/neg_elbo_measured_cells", curve[-1][1], step)
        if writer is not None:
            if val is not None:
                writer.add_scalar("validation/best_step", min(curve, key=lambda s: s[1])[0], n_steps)
            writer.close()
        self.net_.eval()
        return curve

    @torch.no_grad()
    def _validation_loss(self, x, m, c) -> float:
        """Negative ELBO on the measured cells of validation mice (posterior-mean z, so deterministic)."""
        self.net_.eval()
        h = self.net_.encoder(torch.cat([x, m, c], dim=1))
        mu, logvar = self.net_.to_mu(h), self.net_.to_logvar(h)
        recon = self.net_.decoder(torch.cat([mu, c], dim=1))
        log_sigma = self.net_.log_sigma
        nll = 0.5 * ((x - recon) / torch.exp(log_sigma)) ** 2 + log_sigma
        kl = -0.5 * (1 + logvar - mu**2 - logvar.exp())
        return float(((m * nll).sum(dim=1) + kl.sum(dim=1)).mean())

    @torch.no_grad()
    def sample(self, conditions: Sequence[str], random_state: int | None = None) -> pd.DataFrame:
        """One synthetic row per entry of ``conditions`` (e.g. ``["F"] * 200``)."""
        torch.manual_seed(self.random_state if random_state is None else random_state)
        c = self._onehot([str(v) for v in conditions])
        z = torch.randn(len(c), self.latent_dim, device=self.device)
        x = self.net_.decode_sample(z, c).cpu().numpy()
        out = pd.DataFrame(x, columns=self.columns_) * self.scale_ + self.mean_
        out[self.condition_name_] = list(conditions)
        return out
