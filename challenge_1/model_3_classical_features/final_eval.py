"""Challenge 1 final evaluation on official split files."""
from pathlib import Path
from batch_evaluation import cli

if __name__ == "__main__":
    cli(1, Path(__file__).resolve().parent)
