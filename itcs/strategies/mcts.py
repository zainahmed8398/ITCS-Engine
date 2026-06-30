"""
Monte Carlo Tree Search (MCTS) strategy.

Builds a tree of reasoning steps where each node represents a partial
reasoning chain.  Uses the classic four-phase loop — Selection,
Expansion, Simulation (Rollout), Backpropagation — with UCB1 for
balancing exploration and exploitation.
"""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass, field
from typing import Any

from itcs.candidate import Candidate
from itcs.inference_engine import InferenceEngine
from itcs.strategies.base import Strategy, StrategyResult
from itcs.verifiers.base import Verifier

logger = logging.getLogger(__name__)


# ======================================================================
# Tree node
# ======================================================================


@dataclass
class MCTSNode:
    """A single node in the MCTS reasoning tree.

    Each node represents one reasoning step.  The full reasoning chain
    is obtained by walking from the root to this node, concatenating
    ``step_text`` values.

    Attributes:
        state: The accumulated text from root to this node (inclusive).
        step_text: The text of *just* this step.
        parent: Parent node (``None`` for root).
        children: Child nodes (expanded reasoning continuations).
        visits: Number of times this node has been visited.
        total_reward: Sum of rewards backpropagated through this node.
        depth: Depth in the tree (root = 0).
    """

    state: str
    step_text: str
    parent: MCTSNode | None = None
    children: list[MCTSNode] = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    depth: int = 0

    @property
    def avg_reward(self) -> float:
        """Average reward across all visits."""
        if self.visits == 0:
            return 0.0
        return self.total_reward / self.visits

    def ucb1(self, exploration_constant: float, parent_visits: int) -> float:
        """Upper Confidence Bound 1 score.

        UCB1 = Q(s) + C * sqrt( ln(N) / n(s) )

        where Q(s) is the average reward, C is the exploration constant,
        N is the parent's visit count, and n(s) is this node's visit count.
        Unvisited nodes return +inf to guarantee exploration.
        """
        if self.visits == 0:
            return float("inf")
        exploitation = self.avg_reward
        exploration = exploration_constant * math.sqrt(
            math.log(parent_visits) / self.visits
        )
        return exploitation + exploration

    @property
    def is_leaf(self) -> bool:
        """True if this node has no children."""
        return len(self.children) == 0

    def best_child(self, exploration_constant: float) -> MCTSNode:
        """Select the child with the highest UCB1 score."""
        return max(
            self.children,
            key=lambda c: c.ucb1(exploration_constant, self.visits),
        )

    def most_visited_child(self) -> MCTSNode:
        """Select the child with the most visits (for final selection)."""
        return max(self.children, key=lambda c: c.visits)


# ======================================================================
# MCTS Strategy
# ======================================================================


class MCTS(Strategy):
    """Monte Carlo Tree Search for reasoning.

    Algorithm (per iteration):
        1. **Selection** — Traverse from root to a leaf using UCB1.
        2. **Expansion** — Generate ``n_expansions`` child reasoning
           steps from the leaf via the LLM.
        3. **Simulation (Rollout)** — Complete the reasoning from one
           expanded child via greedy generation.
        4. **Backpropagation** — Score the completed reasoning with the
           verifier and propagate the reward up the tree.

    After all iterations, the best path is selected by following the
    most-visited children from root to a terminal node.

    Args:
        engine: The inference engine.
        verifier: Verifier for scoring completed reasoning chains.
        n_iterations: Total number of MCTS iterations.
        exploration_constant: *C* in the UCB1 formula.  Default √2
            (≈1.41) balances exploration and exploitation.
        n_expansions: Number of child steps to generate during
            expansion.
        max_depth: Maximum tree depth (number of reasoning steps).
        max_tokens_per_step: Token budget for each step generation.
        rollout_max_tokens: Token budget for rollout completions.
        temperature: Sampling temperature for expansion steps.
        top_p: Nucleus-sampling threshold.
    """

    def __init__(
        self,
        engine: InferenceEngine,
        verifier: Verifier,
        n_iterations: int = 20,
        exploration_constant: float = 1.41,
        n_expansions: int = 3,
        max_depth: int = 10,
        max_tokens_per_step: int = 128,
        rollout_max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> None:
        self.engine = engine
        self.verifier = verifier
        self.n_iterations = n_iterations
        self.exploration_constant = exploration_constant
        self.n_expansions = n_expansions
        self.max_depth = max_depth
        self.max_tokens_per_step = max_tokens_per_step
        self.rollout_max_tokens = rollout_max_tokens
        self.temperature = temperature
        self.top_p = top_p

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, prompt: str, **kwargs: Any) -> StrategyResult:
        """Execute MCTS on *prompt*.

        Returns:
            :class:`StrategyResult` where ``answer`` is the text of the
            best path through the tree.  ``metadata`` includes tree
            statistics.
        """
        n_iterations = kwargs.get("n_iterations", self.n_iterations)

        # Root node — represents the prompt with no generated text yet
        root = MCTSNode(state="", step_text="", depth=0)

        total_nodes = 1

        for iteration in range(n_iterations):
            logger.info("MCTS iteration %d/%d", iteration + 1, n_iterations)

            # 1. SELECTION — traverse to a leaf
            leaf = self._select(root)

            # 2. EXPANSION — generate children at the leaf
            if leaf.depth < self.max_depth:
                new_children = self._expand(prompt, leaf)
                total_nodes += len(new_children)

                if new_children:
                    # Pick one of the new children for simulation
                    sim_node = random.choice(new_children)
                else:
                    sim_node = leaf
            else:
                sim_node = leaf

            # 3. SIMULATION (ROLLOUT) — complete from sim_node
            completed_text = self._simulate(prompt, sim_node)

            # 4. BACKPROPAGATION — score and propagate
            reward = self._evaluate(prompt, completed_text)
            self._backpropagate(sim_node, reward)

        # ---- Extract the best path ----------------------------------------
        best_path = self._best_path(root)
        best_text = best_path[-1].state if best_path else ""

        # Collect all terminal candidates for the result
        all_candidates = self._collect_terminal_candidates(prompt, root)

        logger.info(
            "MCTS: done. total_nodes=%d  root_visits=%d  best_depth=%d",
            total_nodes,
            root.visits,
            len(best_path) - 1,
        )

        return StrategyResult(
            answer=best_text,
            candidates=all_candidates,
            metadata={
                "total_nodes": total_nodes,
                "root_visits": root.visits,
                "max_depth_reached": self._max_depth(root),
                "iterations_run": n_iterations,
                "best_path_depth": len(best_path) - 1,
            },
        )

    # ------------------------------------------------------------------
    # MCTS phases
    # ------------------------------------------------------------------

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Phase 1: Traverse from *node* to a leaf using UCB1."""
        current = node
        while not current.is_leaf:
            current = current.best_child(self.exploration_constant)
        return current

    def _expand(self, prompt: str, node: MCTSNode) -> list[MCTSNode]:
        """Phase 2: Generate child reasoning steps at *node*."""
        context = prompt + node.state

        # Generate multiple step continuations
        continuations = self.engine.generate(
            context,
            n=self.n_expansions,
            temperature=self.temperature,
            top_p=self.top_p,
            max_new_tokens=self.max_tokens_per_step,
            stop_sequences=["\n"],
        )

        new_children: list[MCTSNode] = []
        seen_texts: set[str] = set()

        for cont in continuations:
            step_text = cont.text.strip()

            # Skip empty or duplicate steps
            if not step_text or step_text in seen_texts:
                continue
            seen_texts.add(step_text)

            child_state = node.state + step_text + "\n"
            child = MCTSNode(
                state=child_state,
                step_text=step_text,
                parent=node,
                depth=node.depth + 1,
            )
            node.children.append(child)
            new_children.append(child)

        return new_children

    def _simulate(self, prompt: str, node: MCTSNode) -> str:
        """Phase 3: Rollout — complete the reasoning from *node*.

        Uses greedy decoding (temperature=1.0, no sampling) for
        efficiency, since the rollout only needs a plausible completion
        to evaluate.
        """
        if node.depth >= self.max_depth:
            return node.state

        context = prompt + node.state

        # Greedy completion to finish the chain
        completions = self.engine.generate(
            context,
            n=1,
            temperature=1.0,
            max_new_tokens=self.rollout_max_tokens,
        )

        if completions:
            return node.state + completions[0].text
        return node.state

    def _evaluate(self, prompt: str, completed_text: str) -> float:
        """Score a completed reasoning chain using the verifier."""
        candidate = Candidate(
            text=completed_text,
            prompt=prompt,
        )
        return self.verifier.verify(candidate)

    def _backpropagate(self, node: MCTSNode, reward: float) -> None:
        """Phase 4: Propagate *reward* up from *node* to root."""
        current: MCTSNode | None = node
        while current is not None:
            current.visits += 1
            current.total_reward += reward
            current = current.parent

    # ------------------------------------------------------------------
    # Path extraction
    # ------------------------------------------------------------------

    def _best_path(self, root: MCTSNode) -> list[MCTSNode]:
        """Follow the most-visited children from root to a leaf."""
        path = [root]
        current = root
        while current.children:
            current = current.most_visited_child()
            path.append(current)
        return path

    def _max_depth(self, root: MCTSNode) -> int:
        """Compute the maximum depth of the tree."""
        if root.is_leaf:
            return root.depth
        return max(self._max_depth(c) for c in root.children)

    def _collect_terminal_candidates(
        self, prompt: str, root: MCTSNode
    ) -> list[Candidate]:
        """Walk the tree and collect all leaf nodes as Candidates."""
        terminals: list[Candidate] = []
        stack = [root]
        while stack:
            node = stack.pop()
            if node.is_leaf and node.state:  # skip the empty root
                cand = Candidate(
                    text=node.state,
                    prompt=prompt,
                    reward=node.avg_reward,
                    metadata={
                        "visits": node.visits,
                        "depth": node.depth,
                        "avg_reward": node.avg_reward,
                    },
                )
                terminals.append(cand)
            stack.extend(node.children)

        # Sort by avg_reward (best first)
        terminals.sort(
            key=lambda c: c.metadata.get("avg_reward", 0.0),
            reverse=True,
        )
        return terminals

    def __repr__(self) -> str:
        return (
            f"MCTS(n_iterations={self.n_iterations}, "
            f"C={self.exploration_constant}, "
            f"n_expansions={self.n_expansions}, "
            f"max_depth={self.max_depth})"
        )
