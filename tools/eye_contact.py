"""Correction du regard via NVIDIA Maxine Eye Contact (API hébergée). La clé est lue dans .env, jamais affichée."""
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CLIENT_DIR = ROOT / "tools" / "nim-clients" / "eye-contact" / "scripts"
TARGET = "grpc.nvcf.nvidia.com:443"
FUNCTION_ID = "480bffcb-6fea-4571-9741-eb50212c9c0f"


def main(src: str, dst: str) -> int:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        print("NVIDIA_API_KEY manquante dans .env", file=sys.stderr)
        return 1
    cmd = [
        sys.executable, "eye-contact.py", "--preview-mode",
        "--target", TARGET, "--function-id", FUNCTION_ID, "--api-key", api_key,
        "--input", str(Path(src).resolve()), "--output", str(Path(dst).resolve()),
    ]
    return subprocess.run(cmd, cwd=CLIENT_DIR).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
