"""Create random local Compose credentials once. Never replace an existing file."""
import secrets
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/compose_env.py PATH_OUTSIDE_REPO")
    path = Path(sys.argv[1]).expanduser().resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]):
        raise SystemExit("Choose a private path outside the repository.")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="ascii") as out:
            for key in ("FG_ADMIN_PASSWORD", "FG_API_PASSWORD"):
                print(f"{key}={secrets.token_hex(32)}", file=out)
    except FileExistsError:
        print("Using existing credentials.")
