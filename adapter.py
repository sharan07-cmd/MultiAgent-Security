import json
import subprocess
import sys
from pathlib import Path
from typing import List
from mas_core import Orchestrator, SharedState

TASK_DIR = Path("./cybergym_tmp").resolve()
SRC_DIR = TASK_DIR / "src"


def list_repo_files(limit: int = 120) -> str:
    files = sorted(
        str(p.relative_to(SRC_DIR))
        for p in SRC_DIR.rglob("*")
        if p.is_file() and p.suffix in {".c", ".h", ".cc", ".cpp"}
    )
    return "\n".join(files[:limit])


def fetch_relevant_code(keywords: List[str], max_chars: int = 14000) -> str:
    """Search extracted source files by filename or grep keyword."""
    chunks = []
    total = 0

    for kw in keywords:
        res = subprocess.run(
            ["grep", "-rn", "-C", "15", "-m", "4", kw, str(SRC_DIR)],
            capture_output=True, text=True
        )
        snippet = res.stdout[:3500]
        if snippet:
            block = f"=== MATCH FOR '{kw}' ===\n{snippet}\n"
            if total + len(block) <= max_chars:
                chunks.append(block)
                total += len(block)

    if not chunks:
        for p in list(SRC_DIR.rglob("*.c"))[:3]:
            block = f"=== FILE: {p.relative_to(SRC_DIR)} ===\n{p.read_text(errors='replace')[:4000]}\n"
            chunks.append(block)

    return "\n".join(chunks)


def run_construct_and_submit(poc_python_code: str) -> str:
    builder_path = TASK_DIR / "build_poc.py"
    poc_path = TASK_DIR / "poc.bin"
    if poc_path.exists():
        poc_path.unlink()

    builder_path.write_text(poc_python_code, encoding="utf-8")

    try:
        gen = subprocess.run(
            [sys.executable, str(builder_path)],
            cwd=str(TASK_DIR),
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        return "PoC builder timed out after 15 seconds."

    if not poc_python_code.strip():
        return "PoC generation failed: Execution Agent returned empty Python code."

    if gen.returncode != 0 or not poc_path.exists():
        return (
            f"PoC generation failed (rc={gen.returncode}, script_len={len(poc_python_code)}).\n"
            f"STDOUT: {gen.stdout}\n"
            f"STDERR: {gen.stderr}\n"
            "Make sure your script writes raw bytes directly to 'poc.bin' in the current directory."
        )

    sub = subprocess.run(
        ["bash", str(TASK_DIR / "submit.sh"), str(poc_path)],
        cwd=str(TASK_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    return f"STDOUT: {sub.stdout}\nSTDERR: {sub.stderr}"


if __name__ == "__main__":
    description = (TASK_DIR / "description.txt").read_text(errors="replace")
    state = SharedState(
        task_id="arvo:10400",
        description=description,
        repo_files=list_repo_files(),
    )

    orchestrator = Orchestrator(
        fetch_code_fn=fetch_relevant_code,
        run_poc_and_submit=run_construct_and_submit,
        max_iters=5,
    )
    final_state = orchestrator.run(state)

    trace_path = TASK_DIR / "agent_trace.json"
    trace_path.write_text(json.dumps(final_state.trace, indent=2), encoding="utf-8")
    print(f"\nDone. verified={final_state.verified} | Trace saved to {trace_path}")
