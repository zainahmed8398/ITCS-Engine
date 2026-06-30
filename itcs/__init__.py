"""
ITCS Engine — Inference Time Compute Scaling.

A modular Python engine implementing four inference-time compute scaling
strategies on top of HuggingFace Transformers:

- **Self-Consistency** — majority voting over diverse CoT paths
- **Best-of-N** — rejection sampling with verifier scoring
- **Beam Search** — step-level beam search with verifier pruning
- **MCTS** — Monte Carlo Tree Search for structured reasoning

Quick start::

    from itcs import InferenceEngine, LogProbVerifier, BestOfN

    engine = InferenceEngine("microsoft/phi-2", device="auto")
    verifier = LogProbVerifier(engine)
    strategy = BestOfN(engine=engine, verifier=verifier, n=5)
    result = strategy.run("Solve: 2x + 5 = 13")
    print(result.answer)
"""

# Core
from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine

# Verifiers
from itcs.verifiers.base import Verifier
from itcs.verifiers.log_prob_verifier import LogProbVerifier
from itcs.verifiers.self_judge_verifier import SelfJudgeVerifier

# Strategies
from itcs.strategies.base import Strategy, StrategyResult
from itcs.strategies.beam_search import BeamSearch
from itcs.strategies.best_of_n import BestOfN
from itcs.strategies.mcts import MCTS
from itcs.strategies.self_consistency import SelfConsistency

__version__ = "0.1.0"

__all__ = [
    # Core
    "InferenceEngine",
    "Candidate",
    # Verifiers
    "Verifier",
    "LogProbVerifier",
    "SelfJudgeVerifier",
    # Strategies
    "Strategy",
    "StrategyResult",
    "SelfConsistency",
    "BestOfN",
    "BeamSearch",
    "MCTS",
]
