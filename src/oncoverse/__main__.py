import sys
from pathlib import Path

from .cli import main


def run() -> int:
    arguments = list(sys.argv[1:])
    return main(arguments)


if __name__ == "__main__":
    raise SystemExit(run())
