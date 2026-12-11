"""Open citation verifier, GRPO citation reward and grounding evaluation harness (Dilemma Labs)."""
__version__ = "0.1.0"
from .verifier import Verifier
from .grpo_reward import CitationReward, citation_reward, open_instruct_score

__all__ = ["Verifier", "CitationReward", "citation_reward", "open_instruct_score", "__version__"]
