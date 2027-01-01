"""Optional model kernels for İstinye TRACE, separate from the offline paper analysis.

A call to reconstruct() uses a single fit, one station and exactly one 28-slot
campaign. Predictions are scored separately for each initialization and
schedule. The caller supplies fold-specific training tensors and weather.
See README for the input contract. This module does not read files.
"""

import numpy as np
import torch
from catboost import CatBoostRegressor
from ncps.torch import CfCCell, LTCCell
from ncps.wirings import FullyConnected
from scipy.optimize import minimize
from torch import nn
from torch.nn import functional as F

SEEDS = (1201, 1202, 1203)
ARCHITECTURES = ("LTC", "CfC", "GRU-D", "TCN")
H, DIM, SUPPORT = 16, 40, 45
BS, Q, UPDATES = 48, 16, 256


class CausalTCN(nn.Module):
    """Three dilated causal convolutional layers, kernel size two."""

    def __init__(self):
        super().__init__()
        self.input = nn.Linear(DIM, H)
        self.layers = nn.ModuleList([nn.Conv1d(H, H, 2, dilation=d) for d in [1, 2, 4]])

    def forward(self, x):
        z = F.silu(self.input(x)).transpose(1, 2)
        for conv in self.layers:
            z = z + F.silu(conv(F.pad(z, (conv.dilation[0], 0))))
        return z[:, :, -1]


class ReferenceTCN(nn.Module):
    """Map an eight-step external history to a site-centred anomaly."""

    def __init__(self):
        super().__init__()
        self.cell = CausalTCN()
        self.readout = nn.Linear(H, 1)

    def forward(self, x):
        return self.readout(self.cell(x)).squeeze(-1)


class MissingGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.wx = nn.Parameter(torch.full((2,), 0.3))
        self.bx = nn.Parameter(torch.zeros(2))
        self.decay = nn.Linear(1, H)
        self.gru = nn.GRUCell(SUPPORT, H)

    def forward(self, x, h, last):
        mask = x[:, 2:3]
        gap = x[:, 4:5]
        obs = x[:, :2]
        # Training-centred concentration and network residual fall back to zero.
        val = (
            mask * obs + (1 - mask) * torch.exp(-F.relu(gap * self.wx + self.bx)) * last
        )
        out = self.gru(
            torch.cat([val, x[:, 2:]], 1), torch.exp(-F.relu(self.decay(gap))) * h
        )
        return out, mask * obs + (1 - mask) * last


class Causal(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(SUPPORT, H)
        self.layers = nn.ModuleList(
            [nn.Conv1d(H, H, 2, dilation=d) for d in (1, 2, 4, 8, 16)]
        )

    def forward(self, x):
        u = F.silu(self.inp(x)).transpose(1, 2)
        for layer in self.layers:
            u = u + F.silu(layer(F.pad(u, (layer.dilation[0], 0))))
        return u.transpose(1, 2)


class EpisodeNet(nn.Module):
    def __init__(self, model, seed):
        super().__init__()
        self.model = model
        if model == "LTC":
            self.cell = LTCCell(
                FullyConnected(H, erev_init_seed=seed),
                in_features=SUPPORT,
                ode_unfolds=3,
                implicit_param_constraints=True,
            )
        elif model == "CfC":
            self.cell = CfCCell(SUPPORT, H, backbone_units=24, backbone_layers=1)
        elif model == "GRU-D":
            self.cell = MissingGRU()
        elif model == "TCN":
            self.cell = Causal()
        else:
            raise KeyError(model)
        self.key = nn.Linear(H, H)
        self.project = nn.Sequential(nn.Linear(DIM, 16), nn.SiLU())
        self.query = nn.Sequential(
            nn.Linear(16 * 8 + DIM, 32), nn.SiLU(), nn.Linear(32, H)
        )
        self.readout = nn.Sequential(
            nn.Linear(3 * H + 1 + DIM, 32), nn.SiLU(), nn.Linear(32, 1)
        )

    def encode(self, x):
        if self.model == "TCN":
            return self.cell(x)
        h = x.new_zeros((x.shape[0], H))
        last = x.new_zeros((x.shape[0], 2))
        ys = []
        for step in x.unbind(1):
            if self.model == "GRU-D":
                h, last = self.cell(step, h, last)
                y = h
            else:
                # Actual elapsed time in units of 13 days, not the row index.
                y, h = self.cell(step, h, step[:, 3:4])
            ys.append(y)
        return torch.stack(ys, 1)

    def forward(self, x, q):
        # x [batch,28,45]. q [batch,n_queries,8,40].
        z = self.encode(x)
        today = q[:, :, -1, :]
        p = self.query(torch.cat([self.project(q).flatten(2), today], -1))
        logits = torch.bmm(p, self.key(z).transpose(1, 2)) / 4.0
        valid = x[:, :, 2:3]
        weights = F.softmax(
            logits.masked_fill(valid.transpose(1, 2) < 0.5, -1.0e4), dim=2
        )
        # The weighted support term explicitly links a query to earlier station observations.
        context = torch.bmm(weights, z)
        residual = x[:, :, 1:2]
        anomaly = residual - (residual * valid).sum(1, keepdim=True) / valid.sum(
            1, keepdim=True
        ).clamp_min(1.0)
        disp = torch.bmm(weights, anomaly)
        end = z[:, -1:, :].expand(-1, q.shape[1], -1)
        return self.readout(torch.cat([p, end, context, disp, today], -1)).squeeze(-1)


def make_batches(i, k, y, histories):
    """Sample training sites, local histories and valid outcomes in this fold."""
    # Same sequence of stations, contexts and query days across architectures and treatments.
    rng = np.random.default_rng(10000 * i + SEEDS[k] + 31000)
    station = rng.integers(len(y), size=(UPDATES, BS))
    episodes = station * histories + rng.integers(histories, size=station.shape)
    days = np.empty((UPDATES, BS, Q), dtype=np.int64)
    for j in range(len(y)):
        ix = station == j
        valid = np.flatnonzero(np.isfinite(y[j]))
        days[ix] = j * y.shape[1] + rng.choice(valid, size=(ix.sum(), Q), replace=True)
    return episodes, days


def _optimize(model, batches, lr, device):
    model.to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=0.01,
        fused=torch.device(device).type == "cuda",
    )
    for inputs, target in batches:
        opt.zero_grad(set_to_none=True)
        F.mse_loss(model(*inputs), target).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
    return model.eval()


def fit_external(fold, seed, x, y, device="cpu"):
    """Fit both external models to standardized, site-centred residuals.

    x has shape (examples, 8, 40). y is the scaled residual vector.
    Exclude the held-out region before constructing either training array.
    """
    trees = CatBoostRegressor(
        iterations=160,
        depth=6,
        learning_rate=0.06,
        l2_leaf_reg=5,
        loss_function="RMSE",
        verbose=False,
        thread_count=2,
        random_seed=seed,
        allow_writing_files=False,
    )
    trees.fit(x.reshape(-1, 320), y)
    torch.manual_seed(seed)
    inputs = torch.as_tensor(x, dtype=torch.float32, device=device)
    target = torch.as_tensor(y, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed + 10000 * fold)
    indices = rng.integers(len(x), size=(UPDATES, 768))
    batches = (((inputs[idx],), target[idx]) for idx in indices)
    return trees, _optimize(ReferenceTCN(), batches, 0.005, device)


def fit_direct(fold, seed, train, center, q, y, device="cpu"):
    """Fit the four local-history encoders for one fold and initialization.

    train[site,history,slot,feature] holds the 64 histories. center holds
    their scaled mean offsets. q[site,day,lag,feature] and y[site,day]
    hold the next year's external predictors and scaled residuals.
    """

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    episodes, days = make_batches(fold, SEEDS.index(seed), y, train.shape[1])
    x = tensor(train.reshape(-1, 28, SUPPORT))
    centre = tensor(center.ravel())
    query = tensor(q.reshape(-1, 8, DIM))
    target = tensor(y.ravel())

    def batches():
        for ep, d in zip(episodes, days):
            yield (x[ep], query[d]), target[d] - centre[ep, None]

    models = []
    for arch in ARCHITECTURES:
        torch.manual_seed(seed)
        models.append(_optimize(EpisodeNet(arch, seed), batches(), 0.004, device))
    return models


def daily_features(components, weather, day_of_year, site):
    """Build 29 unscaled channels for one site, ordered by date.

    Components are station values for ICOS or regional medians for NO2,
    ordered by distance after geographic exclusion. The baseline uses the
    preceding 30 days, never the date being reconstructed.
    """
    if (
        components.ndim != 2
        or components.shape[1] < 3
        or weather.shape != (len(components), 13)
    ):
        raise ValueError(
            "Expected at least three reference columns and 13 weather features"
        )
    valid = np.isfinite(components).sum(axis=1) >= 3
    net = np.full(len(components), np.nan)
    net[valid] = np.nanmedian(components[valid], axis=1)
    baseline = np.full_like(net, np.nan)
    for i in range(10, len(net)):
        past = net[max(0, i - 30) : i]
        if np.isfinite(past).sum() >= 10:
            baseline[i] = np.nanmean(past)
    phase = (np.asarray(day_of_year) - 1) * (2 * np.pi / 365.25)
    return np.column_stack(
        (
            net,
            net - baseline,
            components[:, :3] - baseline[:, None],
            weather,
            np.sin(phase),
            np.cos(phase),
            np.broadcast_to(site, (len(net), 9)),
        )
    )


def windows(raw, mean, sd):
    """Make lagged inputs using training-fold means and standard deviations."""
    lags = np.array([14, 10, 7, 4, 3, 2, 1, 0])
    step = np.r_[1, -np.diff(lags)]
    x = raw[np.maximum(0, np.arange(len(raw))[:, None] - lags)]
    normalized = np.clip((x - mean) / sd, -6, 6)
    normalized[~np.isfinite(normalized)] = 0
    valid = np.isfinite(x[:, :, :5])
    elapsed = np.broadcast_to(step[None, :, None], (*valid.shape[:2], 1))
    gap = np.broadcast_to(elapsed, valid.shape).copy()
    for j in range(1, len(step)):
        gap[:, j] += gap[:, j - 1] * ~valid[:, j - 1]
    return np.ascontiguousarray(
        np.concatenate((normalized, valid, gap / 4, elapsed / 4), axis=2), np.float32
    )


def training_arrays(fold, inputs, labels, split=365):
    """Prepare one outer fold from two years of geographically eligible sites.

    Each inputs entry is the output of daily_features. labels holds the
    corresponding daily observations. Use matching station order. The held
    region must already have been excluded from both inputs and labels.
    """
    if not len(inputs) or len(inputs) != len(labels):
        raise ValueError("Expected observations for each training site")
    rows = np.concatenate(inputs)
    mean, sd = np.nanmean(rows, axis=0), np.nanstd(rows, axis=0)
    sd[sd < 1e-7] = 1
    mu, obs_sd = np.nanmean(np.concatenate(labels)), np.nanstd(np.concatenate(labels))
    centered = []
    external_x = []
    sites = []
    for j, (raw, values) in enumerate(zip(inputs, labels)):
        residual = values - raw[:, 0]
        slots = np.flatnonzero(np.isfinite(residual) & (np.arange(len(raw)) >= 30))
        if not len(slots):
            raise ValueError("Training site has no valid residuals after warm-up")
        context = windows(raw, mean, sd)
        external_x.append(context[slots])
        centered.append(residual[slots] - residual[slots].mean())
        if np.isfinite(residual[split:]).any():
            sites.append((j, values, residual, context))
    signal = np.concatenate(centered)
    scale = signal.std()
    if not sites or not (scale > 0 and obs_sd > 0):
        raise ValueError("Fold needs outcome labels and non-constant observations")
    edges = np.arange(29) * split // 28
    histories, centers, queries, targets = [], [], [], []
    for j, values, residual, context in sites:
        rng = np.random.default_rng(1300000 + 100 * fold + j)
        d = rng.integers(edges[:-1], edges[1:], size=(64, 28))
        y, r = values[d], residual[d]
        valid = np.isfinite(r)
        if not valid.any(axis=1).all():
            raise ValueError("All training histories need a valid pair")
        dt = np.diff(d, axis=1, prepend=d[:, :1] - 1)
        gap = dt.copy()
        for k in range(1, 28):
            gap[:, k] += gap[:, k - 1] * ~valid[:, k - 1]
        z = np.stack(
            (
                np.where(valid, (y - mu) / obs_sd, 0),
                np.where(valid, r / scale, 0),
                valid,
                dt / 13,
                gap / 13,
            ),
            axis=2,
        )
        histories.append(np.concatenate((z, context[d, -1]), axis=2).astype(np.float32))
        centers.append(np.nanmean(r, axis=1) / scale)
        queries.append(context[split:])
        targets.append(residual[split:] / scale)
    return (
        dict(x=np.concatenate(external_x), y=(signal / scale).astype(np.float32)),
        dict(
            train=np.stack(histories),
            center=np.stack(centers),
            q=np.stack(queries),
            y=np.stack(targets),
        ),
        dict(mean=mean, sd=sd, mu=mu, obs_sd=obs_sd, scale=scale),
    )


def fit_weights(err, n):
    """Fit simplex weights from inner-fold errors grouped into n rows per site.

    Columns are external trees and TCN with ridge, then the four direct
    models in ARCHITECTURES order. Return weights and optimality gap.
    """
    n = np.asarray(n, dtype=int)
    if np.any(n <= 0) or err.shape != (n.sum(), 6):
        raise ValueError("Expected six errors per row and positive site counts")
    e = err.astype(float)
    sample = np.repeat(1.0 / (len(n) * n), n)
    gram = e.T @ (sample[:, None] * e)
    gram = gram / max(gram[0, 0], 1.0e-12)

    def objective(w):
        return w @ gram @ w + 0.25 * (w @ w - 1 / 6), 2 * gram @ w + 0.50 * w

    res = minimize(
        objective,
        np.full(6, 1 / 6),
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * 6,
        constraints=dict(
            type="eq", fun=lambda x: x.sum() - 1.0, jac=lambda x: np.ones_like(x)
        ),
        options={"ftol": 1.0e-12, "maxiter": 400},
    )
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x.clip(min=0)
    w /= w.sum()
    grad = objective(w)[1]
    gap = float(grad @ w - grad.min())
    if not (abs(w.sum() - 1) < 1e-12 and (w >= 0).all() and gap < 1e-5):
        raise RuntimeError("Weights failed the simplex optimality check")
    return w, gap


def fit_regional(site_features, site_errors):
    """Fit the transfer correction on held-out predictions within a training fold.

    One matrix per inner site, each with the correction covariates followed
    by six site attributes. Errors are observed minus weighted prediction,
    averaged over histories and seeds. Use only valid rows.
    """
    if len(site_features) != len(site_errors) or not len(site_errors):
        raise ValueError("Expected matched training sites")
    x = np.vstack(site_features).astype(np.float32)
    y = np.concatenate([r - np.mean(r) for r in site_errors])
    counts = np.array([len(r) for r in site_errors])
    weights = np.repeat(1.0 / counts, counts)
    model = CatBoostRegressor(
        depth=4,
        iterations=100,
        learning_rate=0.05,
        loss_function="RMSE",
        l2_leaf_reg=10,
        thread_count=1,
        random_seed=1402,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(x, y, sample_weight=weights / weights.mean())


def history(days, local, external, context, mu, sd, scale):
    """Create the full history and every leave-one-out history independently."""
    y = np.tile(local, (29, 1))
    idx = np.arange(28)
    y[1 + idx, idx] = np.nan
    valid = np.isfinite(y) & np.isfinite(external)
    dt = np.broadcast_to(np.diff(days, prepend=days[0] - 1), y.shape)
    gap = dt.copy()
    for j in range(1, 28):
        gap[:, j] += gap[:, j - 1] * ~valid[:, j - 1]
    residual = np.where(valid, y - external, 0)
    offset = residual.sum(axis=1) / valid.sum(axis=1)
    value = np.where(valid, (y - mu) / sd, 0)
    slots = np.stack([value, residual / scale, valid, dt / 13.0, gap / 13.0], axis=-1)
    inputs = np.broadcast_to(context, (29, 28, DIM))
    return np.concatenate([slots, inputs], axis=-1).astype(np.float32), offset


def _ridge(x, y, query, penalty):
    """Ridge with an unpenalized intercept. Return mean and centred update."""
    mean = x.mean(axis=0)
    u = x - mean
    target = y.mean(axis=0)
    coefs = np.linalg.solve(u.T @ u + penalty * np.eye(x.shape[1]), u.T @ (y - target))
    return target, (query - mean) @ coefs


@torch.inference_mode()
def external_signal(trees, tcn, context, scale):
    """Undo the external fold's target scaling before local calibration."""
    x = torch.as_tensor(
        context, dtype=torch.float32, device=next(tcn.parameters()).device
    )
    return scale * np.column_stack(
        (trees.predict(context.reshape(-1, 320)), tcn(x).cpu().numpy().astype(float))
    )


@torch.inference_mode()
def reconstruct(
    gas,
    days,
    local,
    external,
    context,
    signal,
    weather,
    features,
    regional,
    weights,
    models,
    mu,
    sd,
    scale,
    cut,
):
    """Reconstruct the outcome year with no access to local outcome labels.

    days: sorted zero-based calibration dates. local: 28 paired values (NaN
    for missing). external spans both years, as do context (8 by 40 per day),
    signal (two external model anomalies), weather (13 ridge predictors) and
    features (15 correction predictors, plus seven for CH4).
    regional is the transfer model's outcome-year correction after centring
    on the preceding year. mu, sd and scale come from the direct training fold.
    """
    days, local, weights = map(np.asarray, (days, local, weights))
    if (
        days.shape != (28,)
        or local.shape != (28,)
        or days.dtype.kind not in "iu"
        or not np.all(days[1:] > days[:-1])
        or days[0] < 0
        or days[-1] >= cut
        or cut not in (365, 366)
    ):
        raise ValueError("Expected 28 ordered, distinct dates in the calibration year")
    if gas not in ("NO2", "CO2", "CH4", "N2O") or features.shape != (
        len(external),
        22 if gas == "CH4" else 15,
    ):
        raise ValueError("Unexpected gas or correction feature dimensions")
    if (
        weights.shape != (6,)
        or not np.isfinite(weights).all()
        or weights.min() < 0
        or not np.isclose(weights.sum(), 1)
        or len(models) != 4
    ):
        raise ValueError(
            "Expected six nonnegative weights summing to one and four encoders"
        )
    days = days.astype(int)
    valid = np.isfinite(local) & np.isfinite(external[days])
    target = external[cut:]
    if valid.sum() < 2:
        return target.copy()

    # Refit the two small regressions after removing each usable local day.
    support = days[valid]
    obs = local[valid]
    residual = (obs - external[support])[:, None] - signal[support]
    x = weather[support]
    mean, update = _ridge(x, residual, weather[cut:], 20)
    base = target + (signal[cut:] + mean + update) @ weights[:2]
    loo = np.empty(len(obs))
    for j, d in enumerate(support):
        keep = np.arange(len(obs)) != j
        mean, update = _ridge(x[keep], residual[keep], weather[d], 20)
        loo[j] = (
            external[d] * weights[:2].sum() + (signal[d] + mean + update) @ weights[:2]
        )

    hist, offset = history(
        days, local, external[days], context[days, -1], mu, sd, scale
    )
    for w, model in zip(weights[2:], models):
        device = next(model.parameters()).device
        h = torch.as_tensor(hist, device=device)
        query = torch.as_tensor(context, dtype=torch.float32, device=device)
        full = model(h[:1], query[None, cut:])[0].cpu().numpy().astype(float)
        deleted = model(h[1:], query[days, None])[:, 0].cpu().numpy().astype(float)
        base += w * (full * scale + offset[0])
        loo += w * (deleted[valid] * scale + offset[1:][valid] + external[support])

    _, local_update = _ridge(features[support], obs - loo, features[cut:], 28)
    out = base + 0.5 * (local_update + regional)
    if gas in ("NO2", "CH4"):
        median = np.median(obs)
        var = np.var(loo)
        a = min(1.0, np.var(obs) / var) if var > 0 else 1.0
        out = np.maximum(0, median + a * (out - median))
    return out
