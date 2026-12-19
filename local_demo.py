"""Local research demo. From the repository root with Python 3.12:
    python -m pip install -e ".[demo]"
    python local_demo.py /path/to/loopmap.safetensors

Use a trusted checkpoint from https://huggingface.co/facebook/loopmap.
Use non-sensitive sample footage only. Follow the repository LICENSE.
Open http://127.0.0.1:7860 on the same computer. Select COLMAP (.zip)
for export. Extract outside Git and check for images and sparse camera
data before opening the dataset in LichtFeld Studio. If images are
absent, supply matching frames with the exact registered filenames.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    demo = root / "demo" / "demo_gradio.py"
    weights = args.checkpoint.expanduser().resolve()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535.")
    if not weights.is_file() or weights.suffix != ".safetensors" or not weights.stat().st_size:
        parser.error("Provide a nonempty local .safetensors checkpoint.")
    if not demo.is_file():
        parser.error("Keep local_demo.py in the LoopMap repository root.")
    return subprocess.call([sys.executable, str(demo), "--checkpoint", str(weights),
                            "--host", "127.0.0.1", "--port", str(args.port)], cwd=root)


if __name__ == "__main__":
    sys.exit(main())
