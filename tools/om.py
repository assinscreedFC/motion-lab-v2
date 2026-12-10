"""Lance un outil d'analyse OpenMontage (vendor/openmontage, AGPLv3, venv dédié) et écrit son résultat en JSON.

Seuls les outils d'analyse sont autorisés : le rendu reste dans le projet Remotion.
Usage (avec le Python du venv OpenMontage) :
  vendor/openmontage/.venv/Scripts/python.exe tools/om.py face_tracker '{"input_path": "work/cut_eyes.mp4"}' out.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OM = ROOT / "vendor" / "openmontage"

TOOLS = {
    "face_tracker": ("tools.analysis.face_tracker", "FaceTracker"),
    "scene_detect": ("tools.analysis.scene_detect", "SceneDetect"),
    "auto_reframe": ("tools.video.auto_reframe", "AutoReframe"),
    "silence_cutter": ("tools.video.silence_cutter", "SilenceCutter"),
}


def run(name: str, inputs: dict, out: Path) -> None:
    if name not in TOOLS:
        raise SystemExit(f"Outil inconnu : {name}. Autorisés : {', '.join(TOOLS)}")
    sys.path.insert(0, str(OM))
    module_name, class_name = TOOLS[name]
    module = __import__(module_name, fromlist=[class_name])
    result = getattr(module, class_name)().execute(inputs)
    payload = result.model_dump() if hasattr(result, "model_dump") else vars(result)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    status = "OK" if payload.get("success", True) else f"ÉCHEC : {payload.get('error')}"
    print(f"{name} {status} -> {out}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    run(sys.argv[1], json.loads(sys.argv[2]), Path(sys.argv[3]))
