from pathlib import Path
import torch
from safeguard.config import AGENTS, ANOMALY_THRESHOLD, DEFAULT_EDGES, WEIGHTS_PATH
from safeguard.encoder import TextEncoder
from safeguard.graph_builder import build_graph
from safeguard.model import GNNDetector
from safeguard.remediator import prune_outgoing_edges


class SafeguardEngine:
    def __init__(
        self,
        weights_path: Path = WEIGHTS_PATH,
        threshold: float = ANOMALY_THRESHOLD,
    ):
        self.threshold = threshold
        self.encoder = TextEncoder()
        self.model = GNNDetector()

        if Path(weights_path).exists():
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state_dict)
        else:
            raise FileNotFoundError(
                f"Trained GNN weights not found at {weights_path}. Run `python3 -m safeguard.trainer` first."
            )
        self.model.eval()

    def init_edges(self) -> set[tuple[str, str]]:
        return set(DEFAULT_EDGES)

    def inspect_and_prune(
        self,
        trace: list[dict],
        active_edges: set[tuple[str, str]],
    ) -> tuple[set[tuple[str, str]], dict[str, float], list[str]]:
        x, a_norm = build_graph(trace, self.encoder)
        with torch.no_grad():
            probs = self.model(x, a_norm)

        scores = {agent: round(float(probs[i]), 4) for i, agent in enumerate(AGENTS)}
        updated_edges, flagged = prune_outgoing_edges(
            active_edges=active_edges,
            scores=scores,
            threshold=self.threshold,
        )
        return updated_edges, scores, flagged
