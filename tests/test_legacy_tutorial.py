import subprocess
import sys
from pathlib import Path


def test_foundations_solution_trains_standalone() -> None:
    solution = Path(__file__).parents[1] / "tutorials" / "1_foundations" / "solution"
    result = subprocess.run(
        [sys.executable, "train.py"],
        cwd=solution,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    lines = result.stdout.splitlines()
    assert len(lines) == 10
    losses = [float(line.split("Loss: ")[1].strip("[]")) for line in lines]
    assert losses[-1] < losses[0]
