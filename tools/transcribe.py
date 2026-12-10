"""Transcription mot à mot (faster-whisper, GPU) vers JSON + texte lisible horodaté."""
import json
import os
import sys
from pathlib import Path

MODEL = "large-v3"
LANGUAGE = "fr"


def add_cuda_dlls() -> None:
    """Rend cuBLAS/cuDNN (paquets pip nvidia-*) visibles pour ctranslate2 sous Windows."""
    import site

    for base in site.getsitepackages():
        nvidia = Path(base) / "nvidia"
        for bin_dir in nvidia.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]


def main(audio: str, out_json: str) -> None:
    add_cuda_dlls()
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL, device="cuda", compute_type="float16")
    segments, info = model.transcribe(
        audio, language=LANGUAGE, word_timestamps=True, vad_filter=False, beam_size=5
    )
    result = []
    for seg in segments:
        result.append(
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "words": [
                    {"start": round(w.start, 3), "end": round(w.end, 3), "word": w.word, "p": round(w.probability, 3)}
                    for w in seg.words
                ],
            }
        )
    Path(out_json).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for s in result:
        print(f"[{s['start']:6.2f} - {s['end']:6.2f}] {s['text']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
