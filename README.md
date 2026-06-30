# ITCS Engine 🚀
### Inference-Time Compute Scaling Engine for LLMs

ITCS Engine is a modular, high-performance Python framework designed to scale test-time compute for Large Language Models using Hugging Face Transformers. By allocating more compute during inference, it improves the model's reasoning, logical planning, and mathematical capabilities.

The engine implements four state-of-the-art inference-time search, sampling, and scaling strategies with a unified API.

---

## 🌟 Supported Strategies

| Strategy | Verifier Required | Description / Mechanism |
| :--- | :---: | :--- |
| **Self-Consistency** | ❌ | Samples multiple reasoning paths and selects the answer using majority voting (Wang et al.). |
| **Best-of-N** | ✅ | Generates $N$ candidates, scores them using a verifier/reward model, and returns the highest-scoring candidate. |
| **Step-Level Beam Search** | ✅ | Performs heuristic beam search at the *reasoning step* level, pruning lower-scored paths at each step. |
| **Monte Carlo Tree Search (MCTS)** | ✅ | Uses UCB1 exploration/exploitation to construct a tree of reasoning steps, executing rollouts and backpropagating scores. |

---

## 🛠️ Installation

Clone the repository and install it in editable mode:

```bash
git clone https://github.com/zainahmed8398/ITCS-Engine.git
cd ITCS-Engine
pip install -e .
```

---

## 🚀 Quick Start & Usage

### 1. Initialize the Inference Engine
The `InferenceEngine` is the unified interface to load models. It supports both Hugging Face Hub IDs and local directory paths, auto-detects CUDA/CPU availability, and handles device/dtype resolution automatically.

```python
from itcs import InferenceEngine

# Auto-detect device and load model from Hugging Face Hub
engine = InferenceEngine("microsoft/phi-2", device="auto")

# Alternatively, load from a local directory directly (no downloading)
# engine = InferenceEngine("/path/to/local/model/directory", device="cpu")
```

---

### 2. Run Self-Consistency (No Verifier Needed)
Generates multiple reasoning paths and resolves the final output by counting the most frequent answer (majority vote).

```python
from itcs import SelfConsistency

# Configure the strategy
strategy = SelfConsistency(
    engine=engine,
    n=10,                      # Generate 10 diverse paths
    temperature=0.7,           # Temperature > 0 for diversity
    answer_pattern=r"(?i)(?:the answer is|answer:)\s*(.+?)[\.\n$]"
)

# Run the strategy
result = strategy.run("If a shirt costs $25 and is on sale for 20% off, what is the sale price?")

print(f"Voted Answer: {result.answer}")
print(f"Confidence: {result.metadata['confidence']:.2%}")
print(f"All Votes: {result.metadata['votes']}")
```

---

### 3. Run Best-of-N (Rejection Sampling)
Generates $N$ completions and selects the best one based on verifier rewards.

```python
from itcs import LogProbVerifier, BestOfN

# Define a verifier (e.g., sequence log-probability verifier)
verifier = LogProbVerifier(engine, length_normalize=True)

# Set up Best-of-N
strategy = BestOfN(engine=engine, verifier=verifier, n=5, temperature=0.7)

# Run
result = strategy.run("Write a python function to check if a number is prime.")
print(f"Selected Candidate:\n{result.answer}")
print(f"Verifier Score: {result.candidates[0].reward:.4f}")
```

---

### 4. Run Step-Level Beam Search
Explores reasoning paths by splitting generation into discrete steps (delimited by newlines or a custom token), keeping the top `beam_width` beams at each step.

```python
from itcs import BeamSearch, LogProbVerifier

verifier = LogProbVerifier(engine)
strategy = BeamSearch(
    engine=engine,
    verifier=verifier,
    beam_width=2,
    num_expansions=3,          # Number of continuations per beam per step
    max_steps=5,               # Max reasoning steps
    step_delimiter="\n"
)

result = strategy.run("Solve step by step: 2x + 5 = 13")
print(result.answer)
```

---

### 5. Run Monte Carlo Tree Search (MCTS)
Builds a tree of reasoning steps where each node represents a partial reasoning chain. Uses UCB1 to balance exploration and exploitation, generates rollouts, and propagates rewards.

```python
from itcs import MCTS, LogProbVerifier

verifier = LogProbVerifier(engine)
strategy = MCTS(
    engine=engine,
    verifier=verifier,
    n_iterations=20,           # Number of MCTS rollouts
    exploration_constant=1.41, # C parameter in UCB1 (sqrt(2))
    n_expansions=3,            # Branching factor per node
    max_depth=5                # Max reasoning depth
)

result = strategy.run("Prove that the sum of two even numbers is even.")
print(f"MCTS Found Solution:\n{result.answer}")
print(f"Tree Statistics: {result.metadata}")
```

---

## 🧠 Pluggable & Custom Verifiers

You can define your own verifier (e.g. scoring using a custom reward model, a regex verifier, or a sandbox execution output) by subclassing `Verifier`:

```python
from itcs import Verifier, Candidate

class KeywordRewardVerifier(Verifier):
    def __init__(self, positive_words: list[str]):
        self.words = [w.lower() for w in positive_words]
        
    def verify(self, candidate: Candidate) -> float:
        text = candidate.text.lower()
        score = sum(1.0 for w in self.words if w in text)
        return score

# Inject your custom verifier into any strategy
my_verifier = KeywordRewardVerifier(positive_words=["step", "therefore", "consequently"])
strategy = BestOfN(engine=engine, verifier=my_verifier, n=5)
```

We also include two off-the-shelf verifiers out of the box:
* `LogProbVerifier`: Evaluates candidates based on their sequence log-probability under the model.
* `SelfJudgeVerifier`: Evaluates candidates by asking the model to score its own response from 1 to 10.

---

## 🏗️ System Architecture

```
                       User Code
                           │
                           ▼
     ┌───────────────────────────────────────────┐
     │                Strategy                   │
     │ (SelfConsistency | BestOfN | Beam | MCTS) │
     └─────────────┬───────────────────────┬─────┘
                   │                       │
                   ▼                       ▼
     ┌───────────────────────────┐   ┌───────────┐
     │      InferenceEngine      │◄──┤ Verifier  │
     └─────────────┬─────────────┘   └───────────┘
                   │
                   ▼
     ┌───────────────────────────┐
     │ HuggingFace Transformers  │
     └───────────────────────────┘
```

1. **Composition**: Strategies depend on `InferenceEngine` and `Verifier`.
2. **Decoupled Scoring**: The `Verifier` is isolated from the generation logic, allowing easy plug-and-play of custom or external reward models.
3. **Data Flow**: All strategies operate on and return `Candidate` objects containing raw text, tokens, rewards, and optional token-level logits/log-probs.

---

## 📄 License
This project is licensed under the MIT License.
