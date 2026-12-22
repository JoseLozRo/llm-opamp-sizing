"""
The Gaussian processes and the choice of the next design (PLAN_BO.md section 6): one SingleTaskGP for -log(power),
one per constraint, and constrained Thompson sampling.
"""
import numpy as np
import torch
from botorch.exceptions.errors import ModelFittingError
from botorch.fit import fit_gpytorch_mll
from botorch.generation.sampling import ConstrainedMaxPosteriorSampling
from botorch.models import ModelListGP, SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch import settings
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood

from agent.suggest import at_coords
from bo import config as bc
from surrogate import dataset_v2 as dv


def _new(X, y):
    """An unfitted model with standardized outputs. y: one column."""
    kernel = ScaleKernel(MaternKernel(nu=2.5, ard_num_dims=X.shape[-1], lengthscale_constraint=Interval(*bc.LENGTHSCALE)))
    return SingleTaskGP(X, y, likelihood=GaussianLikelihood(noise_constraint=Interval(*bc.NOISE)), covar_module=kernel,
                        outcome_transform=Standardize(m=1))


def _settings_of(model):
    """The fitted numbers (mean, scale, length scales, noise), without the outputs' standardization."""
    return {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("outcome_transform")}


class Models:
    def __init__(self):
        self.failed_fits = 0                             # over the whole run
        self.reset()

    def reset(self):
        """Forget everything, after a restart."""
        self.gps, self.good, self.Y = [], [], None

    def fit(self, X, Y):
        """Fit every output anew. A fit that fails keeps that model's last good settings (12.1).
        Returns the outputs whose fit failed."""
        tX, failed = torch.tensor(X, dtype=torch.double), []
        self.good = self.good or [None] * Y.shape[1]
        self.gps, self.Y = [], Y.copy()
        for j in range(Y.shape[1]):
            y = torch.tensor(Y[:, j:j + 1], dtype=torch.double)
            gp = _new(tX, y)
            try:
                fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
                self.good[j] = _settings_of(gp)
            except ModelFittingError:
                failed.append(j)
                gp = _new(tX, y)                         # BoTorch's starting values
                if self.good[j] is not None:
                    gp.load_state_dict(self.good[j], strict=False)
            self.gps.append(gp)
        self.failed_fits += len(failed)
        return failed

    def extend(self, X, Y):
        """Add the new designs without refitting (levels B and C): fitted settings, standardization and the values
        of the designs already in the models stay as they were at the last fit."""
        n = len(self.Y)
        self.Y = np.vstack([self.Y, Y[n:]])
        tX, old = torch.tensor(X, dtype=torch.double), self.gps
        self.gps = []
        for j, before in enumerate(old):
            y, t = torch.tensor(self.Y[:, j:j + 1], dtype=torch.double), before.outcome_transform
            gp = _new(tX, y)
            gp.load_state_dict(before.state_dict())      # the standardization of the last fit included
            gp.set_train_data(targets=((y - t.means) / t.stdvs).squeeze(-1), strict=False)
            self.gps.append(gp)

    def choose(self, U):
        """Constrained Thompson sampling: the position in U (0-1 coordinates) of the design to simulate next."""
        tU = torch.tensor(U, dtype=torch.double)
        # exact sampling: above 800 points GPyTorch would switch to an approximation
        with torch.no_grad(), settings.max_cholesky_size(float("inf")):
            pick = ConstrainedMaxPosteriorSampling(self.gps[0], ModelListGP(*self.gps[1:]), replacement=False)(tU, num_samples=1)
        return int((tU == pick).all(-1).nonzero()[0, 0])


class Proposer:
    """Fits when it is time to, draws the candidates and lets the models choose."""

    def __init__(self, seed, refit):
        self.models, self.every = Models(), bc.REFIT[refit]
        torch.manual_seed(seed)
        self.sobol = torch.quasirandom.SobolEngine(12, scramble=True, seed=seed)     # one sequence for the whole run
        self.fitted = 0                                  # designs in the models at the last fit
        self.stale = True                                # a limit moved, a design turned out broken, or a restart

    def restart(self):
        self.models.reset()
        self.stale = True

    def learn(self, data):
        """Refit, or only add the new designs. Returns what happened, for the log."""
        X, Y = data.targets()
        if self.stale or len(X) - self.fitted >= self.every:
            failed = self.models.fit(X, Y)
            self.fitted, self.stale = len(X), False
            return {"fitted": True, **({"failed_fits": failed} if failed else {})}
        if len(X) > len(self.models.Y):
            self.models.extend(X, Y)
        return {"fitted": False}

    def candidates(self, centre, size, tried):
        """Rounded, untried, buildable designs inside the region; every knob moves."""
        lo, hi = np.clip(centre - size / 2, 0, 1), np.clip(centre + size / 2, 0, 1)
        out, seen = [], set(tried)
        for _ in range(bc.MAX_DRAWS):
            for x in lo + self.sobol.draw(bc.N_CANDIDATES, dtype=torch.double).numpy() * (hi - lo):
                d = at_coords(x)
                key = tuple(d.values())
                if key in seen:
                    continue
                seen.add(key)
                if dv.reject_reason(d) is None:
                    out.append(d)
                    if len(out) == bc.N_CANDIDATES:
                        return out
        return out

    def propose(self, data, size, tried):
        """(next design, or None if no candidate remains; notes for the log)."""
        note = self.learn(data)
        cands = self.candidates(data.centre().u, size, tried)
        note["candidates"] = len(cands)
        if not cands:
            return None, note
        return cands[self.models.choose(np.clip(dv.coords(cands), 0.0, 1.0))], note
