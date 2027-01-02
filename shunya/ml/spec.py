"""Everything that defines a model, as data: what the Models page edits and a training job stores.

An :class:`Experiment` trains every network with every loss on one dataset. Each pair is a :class:`ModelSpec`. This
module does not import PyTorch, so the API can check a request without loading it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from shunya.enums import LiquidityTier
from shunya.ml.features import FEATURES

if TYPE_CHECKING:
    from shunya.ml.model import Model
    from shunya.ml.networks import NetworkFactory

MAX_MODELS = 24
Size = Annotated[int, Field(ge=1, le=256)]
Dropout = Annotated[float, Field(ge=0.0, le=0.8)]


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- networks ---------------------------------------------------------------------------------


class LinearNet(_Spec):
    """A weighted sum of the features. The baseline every deeper network has to beat."""

    kind: Literal["linear"] = "linear"

    @property
    def label(self) -> str:
        """Short name for tables."""
        return "Linear"

    def factory(self) -> NetworkFactory:
        """The network builder."""
        from shunya.ml import networks

        return networks.linear()


class MlpNet(_Spec):
    """Feed-forward layers that score each stock on its own. Finds combinations of features."""

    kind: Literal["mlp"] = "mlp"
    hidden: list[Size] = Field(default=[32, 16], min_length=1, max_length=5, description="Units per layer")
    dropout: Dropout = 0.2

    @property
    def label(self) -> str:
        """Short name for tables."""
        return f"MLP {'-'.join(map(str, self.hidden))}" + (f", dropout {self.dropout:g}" if self.dropout != 0.2 else "")

    def factory(self) -> NetworkFactory:
        """The network builder."""
        from shunya.ml import networks

        return networks.mlp(self.hidden, self.dropout)


class GruNet(_Spec):
    """A recurrent network that reads the last days of each stock in order. Slowest to train."""

    kind: Literal["gru"] = "gru"
    hidden: Size = Field(default=32, description="Units")
    lookback: int = Field(default=10, ge=2, le=60, description="Days it reads")
    dropout: Dropout = 0.2

    @property
    def label(self) -> str:
        """Short name for tables."""
        return f"GRU {self.hidden}, {self.lookback} days" + (f", dropout {self.dropout:g}" if self.dropout != 0.2 else "")

    def factory(self) -> NetworkFactory:
        """The network builder."""
        from shunya.ml import networks

        return networks.gru(self.hidden, self.dropout)


class AttentionNet(_Spec):
    """A transformer layer across the stocks of a day, so a stock's score depends on the others."""

    kind: Literal["attention"] = "attention"
    width: Size = Field(default=32, description="Units per stock")
    heads: int = Field(default=4, ge=1, le=16, description="Attention heads")
    dropout: Dropout = 0.2

    @model_validator(mode="after")
    def _divisible(self) -> AttentionNet:
        if self.width % self.heads:
            raise ValueError("width must be a multiple of heads")
        return self

    @property
    def label(self) -> str:
        """Short name for tables."""
        return f"Attention {self.width}x{self.heads}" + (f", dropout {self.dropout:g}" if self.dropout != 0.2 else "")

    def factory(self) -> NetworkFactory:
        """The network builder."""
        from shunya.ml import networks

        return networks.attention(self.width, self.heads, self.dropout)


Network = Annotated[LinearNet | MlpNet | GruNet | AttentionNet, Field(discriminator="kind")]
NETWORKS: tuple[type[_Spec], ...] = (LinearNet, MlpNet, GruNet, AttentionNet)

# --- losses -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class LossInfo:
    """How a loss is shown; ``portfolio`` losses make the network output the positions themselves."""

    label: str
    description: str
    portfolio: bool = False


LossName = Literal["mse", "huber", "ic", "pairwise", "direction", "sharpe", "utility", "downside"]
LOSS_INFO: dict[str, LossInfo] = {
    "ic": LossInfo("Correlation (IC)", "Predictions should line up with later returns; their size does not matter."),
    "pairwise": LossInfo("Pairwise ranking", "Of two stocks on the same day, the better one should score higher."),
    "mse": LossInfo("Squared error", "Predict each stock's return against the day's average. Sensitive to extremes."),
    "huber": LossInfo("Huber", "Like squared error, but single extreme returns count less."),
    "direction": LossInfo("Direction", "Will a stock beat the day's average, yes or no."),
    "sharpe": LossInfo("Sharpe", "The network picks positions; maximize return for risk after costs.", True),
    "utility": LossInfo("Return minus risk", "The network picks positions; maximize return minus a charge for swings.", True),
    "downside": LossInfo("Downside", "The network picks positions; only losing days count as risk.", True),
}

# --- dataset, training and portfolio ----------------------------------------------------------


class DatasetSpec(_Spec):
    """Which stocks, which features, and what to predict."""

    tier: LiquidityTier | None = Field(default=LiquidityTier.TOP500, description="Most traded companies of each month")
    index: str | None = Field(default=None, max_length=64)
    universe_id: str | None = Field(default=None, max_length=64)
    features: list[str] = Field(default=list(FEATURES), min_length=1)
    scaling: Literal["rank", "zscore", "none"] = "rank"
    horizon: int = Field(default=21, ge=1, le=126, description="Days ahead to predict")
    neutral: bool = Field(default=True, description="Predict only what beta and volatility do not explain")
    first_test: date = Field(default=date(2019, 1, 1), description="First predicted day; earlier data only trains")
    valid_days: int = Field(default=252, ge=20, le=756, description="Days held back to decide when to stop training")

    @field_validator("features")
    @classmethod
    def _known(cls, v: list[str]) -> list[str]:
        unknown = [name for name in v if name not in FEATURES]
        if unknown:
            raise ValueError(f"unknown features: {', '.join(unknown)}")
        return [name for name in FEATURES if name in v]

    @model_validator(mode="after")
    def _one_universe(self) -> DatasetSpec:
        if sum(map(bool, (self.tier, self.index, self.universe_id))) != 1:
            raise ValueError("choose exactly one of tier, index and universe_id")
        return self

    @property
    def filings(self) -> bool:
        """Whether any feature needs company filings."""
        return any(FEATURES[name].filings for name in self.features)


class TrainingSpec(_Spec):
    """How the networks are fitted."""

    epochs: int = Field(default=40, ge=1, le=300, description="Most passes over the data")
    patience: int = Field(default=6, ge=1, le=100, description="Stop after this many passes without improvement")
    learning_rate: float = Field(default=1e-3, gt=0, le=0.1)
    weight_decay: float = Field(default=1e-2, ge=0, le=1)
    seeds: int = Field(default=3, ge=1, le=10, description="Networks averaged per year")


class PortfolioSpec(_Spec):
    """How predictions become positions."""

    long_only: bool = Field(default=False, description="Buy only; otherwise also sell short")
    max_weight: float = Field(default=0.05, gt=0, le=1, description="Largest position, for score losses")
    cost: float = Field(default=0.001, ge=0, le=0.05, description="Cost per unit traded that portfolio losses learn with")


class ModelSpec(_Spec):
    """One network trained with one loss."""

    dataset: DatasetSpec = DatasetSpec()
    network: Network = MlpNet()
    loss: LossName = "ic"
    training: TrainingSpec = TrainingSpec()
    portfolio: PortfolioSpec = PortfolioSpec()

    def strategy_config(self) -> dict[str, Any]:
        """Settings that turn the model's output into positions in the backtest."""
        common = {"execution_mode": "open", "nan_policy": "zero_fill", "long_only": self.portfolio.long_only}
        if LOSS_INFO[self.loss].portfolio:
            return common | {"neutralization": "none", "exposure": "signal"}
        # Holding the average of the last predictions matches the horizon and keeps trading low.
        hold = {"decay_mode": "linear", "decay_window": min(self.dataset.horizon, 63)}
        return common | hold | {"neutralization": "market", "max_single_weight": self.portfolio.max_weight}

    def build(self) -> Model:
        """The trainable model (imports PyTorch)."""
        from shunya.ml.model import Model

        d, portfolio = self.dataset, LOSS_INFO[self.loss].portfolio
        return Model(
            features={name: FEATURES[name].compute for name in d.features},
            network=self.network.factory(),
            loss=self.loss,
            horizon=d.horizon,
            neutral=d.neutral and not portfolio,
            long_only=self.portfolio.long_only,
            cost=self.portfolio.cost,
            first_test=d.first_test.isoformat(),
            valid_days=d.valid_days,
            scaling=d.scaling,
            lookback=getattr(self.network, "lookback", 1),
            **self.training.model_dump(),
        )


class Experiment(_Spec):
    """Every network trained with every loss on the same data, so the results can be compared."""

    name: str = Field(min_length=1, max_length=100)
    notes: str | None = Field(default=None, max_length=2000)
    dataset: DatasetSpec = DatasetSpec()
    networks: list[Network] = Field(default=[LinearNet(), MlpNet()], min_length=1)
    losses: list[LossName] = Field(default=["ic", "pairwise"], min_length=1)
    training: TrainingSpec = TrainingSpec()
    portfolio: PortfolioSpec = PortfolioSpec()

    @field_validator("name")
    @classmethod
    def _trimmed(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("give the experiment a name")
        return v.strip()

    @model_validator(mode="after")
    def _grid(self) -> Experiment:
        if len({n.label for n in self.networks}) < len(self.networks) or len(set(self.losses)) < len(self.losses):
            raise ValueError("every network and loss may appear only once")
        if len(self.networks) * len(self.losses) > MAX_MODELS:
            raise ValueError(f"at most {MAX_MODELS} models per experiment")
        return self

    def models(self) -> list[ModelSpec]:
        """One model per network and loss."""
        return [
            ModelSpec(dataset=self.dataset, network=n, loss=loss, training=self.training, portfolio=self.portfolio)
            for n in self.networks
            for loss in self.losses
        ]
