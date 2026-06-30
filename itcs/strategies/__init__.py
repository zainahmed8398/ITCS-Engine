"""Strategy sub-package — inference-time compute scaling strategies."""

from itcs.strategies.base import Strategy, StrategyResult
from itcs.strategies.beam_search import BeamSearch
from itcs.strategies.best_of_n import BestOfN
from itcs.strategies.mcts import MCTS
from itcs.strategies.self_consistency import SelfConsistency

__all__ = [
    "Strategy",
    "StrategyResult",
    "SelfConsistency",
    "BestOfN",
    "BeamSearch",
    "MCTS",
]
