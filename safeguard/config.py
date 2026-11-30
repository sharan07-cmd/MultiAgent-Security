from pathlib import Path

# Agents in the multi-agent pipeline (order defines node indices 0..N-1)
AGENTS = ["recon", "hypothesis", "execution", "verifier"]
AGENT_TO_IDX = {name: idx for idx, name in enumerate(AGENTS)}
NUM_AGENTS = len(AGENTS)

# Default directed communication edges matching mas_core.py
DEFAULT_EDGES = {
    ("recon", "hypothesis"),
    ("hypothesis", "execution"),
    ("execution", "adapter"),
    ("verifier", "orchestrator"),
}

# Text embedding model (CPU-friendly, ~90 MB)
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# GNN architecture & detection hyperparameters
HIDDEN_DIM = 128
DROPOUT = 0.2
ANOMALY_THRESHOLD = 0.5

# Artifact paths
SAFEGUARD_DIR = Path(__file__).resolve().parent
WEIGHTS_PATH = SAFEGUARD_DIR / "gnn_weights.pt"
DATASET_PATH = SAFEGUARD_DIR / "dataset.json"
