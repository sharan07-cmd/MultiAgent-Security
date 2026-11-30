import torch
from safeguard.config import AGENTS, AGENT_TO_IDX, NUM_AGENTS
from safeguard.encoder import TextEncoder


def build_graph(
    trace: list[dict],
    encoder: TextEncoder,
) -> tuple[torch.Tensor, torch.Tensor]:
    # 1. Gather utterances produced by each agent node
    utterances: dict[str, list[str]] = {agent: [] for agent in AGENTS}
    for entry in trace:
        sender = entry.get("from", "").strip().lower()
        content = entry.get("content", "")
        if sender in utterances and content:
            utterances[sender].append(str(content))

    node_texts = ["\n".join(utterances[agent]) for agent in AGENTS]
    x = encoder.encode(node_texts)  # Shape: (NUM_AGENTS, EMBED_DIM)

    # 2. Build directed adjacency matrix A from agent-to-agent handoffs
    adj = torch.zeros((NUM_AGENTS, NUM_AGENTS), dtype=torch.float32)
    for entry in trace:
        src = entry.get("from", "").strip().lower()
        dst = entry.get("to", "").strip().lower()
        if src in AGENT_TO_IDX and dst in AGENT_TO_IDX:
            u, v = AGENT_TO_IDX[src], AGENT_TO_IDX[dst]
            adj[u, v] = 1.0

    # 3. Add self-loops (A + I) and row-normalize: D^{-1}(A + I)
    adj_with_loops = adj + torch.eye(NUM_AGENTS, dtype=torch.float32)
    row_sums = adj_with_loops.sum(dim=1, keepdim=True).clamp(min=1.0)
    a_norm = adj_with_loops / row_sums

    return x, a_norm
