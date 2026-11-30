from safeguard.config import ANOMALY_THRESHOLD


def prune_outgoing_edges(
    active_edges: set[tuple[str, str]],
    scores: dict[str, float],
    threshold: float = ANOMALY_THRESHOLD,
) -> tuple[set[tuple[str, str]], list[str]]:
    flagged = [agent for agent, score in scores.items() if score >= threshold]
    flagged_set = set(flagged)
    updated_edges = {
        edge for edge in active_edges if edge[0] not in flagged_set
    }
    return updated_edges, flagged
