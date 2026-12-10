"""Detourage video (masque alpha de la personne) en local sur GPU.

Modeles : rvm (RobustVideoMatting, MobileNetV3) ou birefnet (BiRefNet).
Sortie : masque gris H.264 (blanc = personne), et optionnellement un WebM VP9 avec alpha.

Exemples :
  python tools/matte.py --model rvm --input work/cut_1080x1920.mp4 --output work/matte_alpha.mp4
    --webm work/cut_rgba.webm
  python tools/matte.py --model rvm --input work/cut_1080x1920.mp4 --output work/x.mp4 --start 300 --max-frames 30
"""

import argparse
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

TOOLS_DIR = Path(__file__).resolve().parent
MATTING_DIR = TOOLS_DIR / "matting"
RVM_DIR = MATTING_DIR / "RobustVideoMatting"
RVM_WEIGHTS = MATTING_DIR / "weights" / "rvm_mobilenetv3.pth"
BIREFNET_DIR = MATTING_DIR / "weights" / "BiRefNet"

OUTPUT_FPS = 30
MATTE_CRF = 12
WEBM_CRF = 18
RVM_MAX_LONG_SIDE = 512
BIREFNET_SIZE = (576, 1024)  # (largeur, hauteur), multiples de 32, format 9:16
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def probe_size(path: Path) -> tuple[int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    width, height = out.split("x")
    return int(width), int(height)


def iter_frames(path: Path, start: int = 0, max_frames: int | None = None) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames (H, W, 3). `start` and `max_frames` are frame counts."""
    width, height = probe_size(path)
    vf_parts = []
    if start or max_frames is not None:
        end = "" if max_frames is None else start + max_frames
        vf_parts.append(f"trim=start_frame={start}" + (f":end_frame={end}" if end != "" else ""))
        vf_parts.append("setpts=N/FRAME_RATE/TB")
    cmd = ["ffmpeg", "-v", "error", "-i", str(path)]
    if vf_parts:
        cmd += ["-vf", ",".join(vf_parts)]
    # passthrough : sans lui ffmpeg duplique la derniere image (932 au lieu de 931 ici).
    cmd += ["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frame_bytes = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


class RvmMatter:
    """RobustVideoMatting : etat recurrent entre images, donc cohérence temporelle."""

    def __init__(self, device: torch.device, downsample_ratio: float | None, width: int, height: int):
        sys.path.insert(0, str(RVM_DIR))
        from model.model import MattingNetwork  # type: ignore[import-not-found]

        self.device = device
        self.net = MattingNetwork("mobilenetv3").eval()
        self.net.load_state_dict(torch.load(RVM_WEIGHTS, map_location="cpu", weights_only=True))
        self.net = self.net.to(device).half()
        if downsample_ratio is None:
            downsample_ratio = min(RVM_MAX_LONG_SIDE / max(width, height), 1.0)
        self.downsample_ratio = downsample_ratio
        self.state: list = [None, None, None, None]

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        src = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).half() / 255
        _fgr, pha, *self.state = self.net(src, *self.state, downsample_ratio=self.downsample_ratio)
        return pha.float().reshape(h, w).cpu().numpy()


class BiRefNetMatter:
    """BiRefNet : image par image, sans etat (pas de lissage temporel)."""

    def __init__(self, device: torch.device, size: tuple[int, int]):
        from transformers import AutoModelForImageSegmentation

        self.device = device
        self.size = size
        self.net = AutoModelForImageSegmentation.from_pretrained(
            str(BIREFNET_DIR), trust_remote_code=True, dtype=torch.float32
        ).eval().to(device)
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).unsqueeze(0).float() / 255
        x = F.interpolate(x, size=(self.size[1], self.size[0]), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        pred = self.net(x)[-1].sigmoid()
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)
        return pred.float().reshape(h, w).cpu().numpy()


def build_matter(model: str, width: int, height: int, ratio: float | None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model == "rvm":
        return RvmMatter(device, ratio, width, height)
    if model == "birefnet":
        return BiRefNetMatter(device, BIREFNET_SIZE)
    raise ValueError(f"modele inconnu : {model}")


def write_matte(
    model: str,
    input_path: Path,
    output_path: Path,
    ratio: float | None = None,
    start: int = 0,
    max_frames: int | None = None,
) -> tuple[int, float]:
    """Ecrit le masque gris H.264 et renvoie (nombre d'images, secondes)."""
    width, height = probe_size(input_path)
    matter = build_matter(model, width, height, ratio)
    encoder = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", str(OUTPUT_FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "slow", "-crf", str(MATTE_CRF), "-pix_fmt", "yuv420p", "-an",
         str(output_path)],
        stdin=subprocess.PIPE,
    )
    count = 0
    started = time.perf_counter()
    try:
        for rgb in iter_frames(input_path, start, max_frames):
            alpha = np.clip(matter(rgb), 0.0, 1.0)
            encoder.stdin.write((alpha * 255 + 0.5).astype(np.uint8).tobytes())
            count += 1
    finally:
        encoder.stdin.close()
        encoder.wait()
    elapsed = time.perf_counter() - started
    return count, elapsed


def write_webm_rgba(input_path: Path, matte_path: Path, webm_path: Path) -> None:
    """Combine la video couleur et le masque en WebM VP9 avec alpha (sans audio)."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(input_path), "-i", str(matte_path),
         "-filter_complex",
         "[0:v]format=yuva420p[v];[1:v]format=gray[a];[v][a]alphamerge[out]",
         "-map", "[out]", "-an",
         "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", str(WEBM_CRF),
         "-auto-alt-ref", "0", str(webm_path)],
        check=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=["rvm", "birefnet"], default="rvm")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="masque gris .mp4")
    parser.add_argument("--webm", type=Path, help="optionnel : sortie WebM VP9 avec alpha")
    parser.add_argument("--ratio", type=float, default=None, help="RVM downsample_ratio (defaut 512/grand cote)")
    parser.add_argument("--start", type=int, default=0, help="premiere image (index)")
    parser.add_argument("--max-frames", type=int, default=None, help="nombre d'images a traiter")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count, elapsed = write_matte(args.model, args.input, args.output, args.ratio, args.start, args.max_frames)
    print(f"{args.model}: {count} images en {elapsed:.1f} s ({count / elapsed:.2f} images/s) -> {args.output}")
    if args.webm:
        write_webm_rgba(args.input, args.output, args.webm)
        print(f"webm alpha -> {args.webm}")


if __name__ == "__main__":
    main()
