"""Stream a small build context for Windows cloud-synced directories."""
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    files = [ROOT / name for name in ("Dockerfile", "requirements-api.txt")]
    files.extend(sorted((ROOT / "src").glob("*.py")))
    with subprocess.Popen(["docker", "build", "-t", "fraudguard-phase7-api:local", "-"],
                          stdin=subprocess.PIPE) as build:
        with build.stdin, tarfile.open(fileobj=build.stdin, mode="w|") as archive:
            for path in files:
                info = tarfile.TarInfo(path.relative_to(ROOT).as_posix())
                info.size = path.stat().st_size
                with path.open("rb") as source:
                    archive.addfile(info, source)
        raise SystemExit(build.wait())
