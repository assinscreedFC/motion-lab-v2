"""Calage mot à mot des sous-titres sur la voix réelle (alignement forcé CTC, wav2vec2 VoxPopuli FR).

Le texte vient du dérush (cuts.json) : on cale ce qui a été dit, pas ce qui était prévu.
Sortie : liste {text, startMs, endMs}, même format que renders/final/words_final.json.

Usage (venv avec torchaudio) :
  .venv-matting/Scripts/python.exe -I tools/align.py <cut.mp4> <cuts.json> <words.json>
"""
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

from num2words import num2words

SR = 16000
SEPARATOR = "|"
SMALL_GAP = 0.12  # s : un blanc plus court entre deux mots est comblé (pas de clignotement du sous-titre)
LEAD = 0.05  # s : le mot s'affiche un peu avant d'être dit (écart mesuré avec le calage validé du reel lait)
ENERGY_FRAME = 0.01  # s
ONSET_ABOVE_FLOOR_DB = 15.0  # même seuil que le dérush
LIGATURES = {"œ": "oe", "æ": "ae"}


def display_words(text: str) -> list[str]:
    """Mots affichés, avec l'espace de tête (format des sous-titres Remotion)."""
    return [f" {w}" for w in text.split()]


def _spell(match: re.Match) -> str:
    number = match.group().replace(",", ".")
    value = float(number) if "." in number else int(number)
    return f" {num2words(value, lang='fr')} "


def _spell_numbers(text: str) -> str:
    return re.sub(r"\d+(?:[.,]\d+)?", _spell, text)


def spoken_form(word: str, labels: tuple[str, ...]) -> list[str]:
    """Le mot tel que le modèle l'entend : minuscules, nombres en lettres, coupé aux apostrophes et tirets."""
    text = _spell_numbers(word.lower())
    out = []
    for part in re.split(r"[^\w]+|_", text):
        chars = []
        for c in part:
            if c in labels and c not in ("-", SEPARATOR):
                chars.append(c)
                continue
            base = unicodedata.normalize("NFKD", LIGATURES.get(c, c))
            chars += [b for b in base if b in labels and b not in ("-", SEPARATOR)]
        if chars:
            out.append("".join(chars))
    return out


def build_targets(words: list[str], labels: tuple[str, ...]) -> tuple[list[int], list[int]]:
    """Identifiants des caractères à aligner, et pour chacun l'indice du mot affiché (-1 = séparateur)."""
    ids: list[int] = []
    owner: list[int] = []
    sep = labels.index(SEPARATOR)
    for i, w in enumerate(words):
        for part in spoken_form(w, labels):
            if ids:
                ids.append(sep)
                owner.append(-1)
            ids += [labels.index(c) for c in part]
            owner += [i] * len(part)
    return ids, owner


def word_times(
    frames: list[tuple[int, int]], owner: list[int], n_words: int, frame_sec: float,
) -> list[tuple[float, float]]:
    """Début et fin de chaque mot affiché ; un mot sans son (ponctuation) prend le temps d'un voisin."""
    spans: dict[int, list[int]] = {}
    for (start, end), i in zip(frames, owner):
        if i >= 0:
            spans.setdefault(i, [start, end])
            spans[i][1] = end
    times: list[tuple[float, float] | None] = [
        (spans[i][0] * frame_sec, spans[i][1] * frame_sec) if i in spans else None for i in range(n_words)
    ]
    for i in range(n_words):
        if times[i] is None and i > 0:
            times[i] = times[i - 1]
    for i in reversed(range(n_words)):
        if times[i] is None and i + 1 < n_words:
            times[i] = times[i + 1]
    return [t if t is not None else (0.0, 0.0) for t in times]


def frame_db(audio, sr: int = SR):
    """Niveau en dB par trame de ENERGY_FRAME."""
    import numpy as np

    hop = int(ENERGY_FRAME * sr)
    n = len(audio) // hop
    frames = np.asarray(audio[: n * hop], dtype=np.float32).reshape(n, hop)
    return 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-10)


def snap_to_onsets(times: list[tuple[float, float]], db, threshold: float) -> list[tuple[float, float]]:
    """Un mot qui commence dans un blanc (fréquent après une pause) démarre à la reprise de la voix."""
    out = []
    for start, end in times:
        k = int(start / ENERGY_FRAME)
        stop = min(int(end / ENERGY_FRAME), len(db))
        if k < stop and db[k] < threshold:
            loud = next((j for j in range(k, stop) if db[j] >= threshold), None)
            if loud is not None:
                start = loud * ENERGY_FRAME
        out.append((start, end))
    return out


def lead(times: list[tuple[float, float]]) -> list[tuple[float, float]]:
    return [(max(0.0, s - LEAD), e) for s, e in times]


def close_gaps(times: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = list(times)
    for i in range(len(out) - 1):
        start, end = out[i]
        nxt = out[i + 1][0]
        if 0 < nxt - end < SMALL_GAP:
            out[i] = (start, nxt)
    return out


def to_rows(words: list[str], times: list[tuple[float, float]]) -> list[dict]:
    return [
        {"text": w, "startMs": round(s * 1000), "endMs": round(e * 1000)} for w, (s, e) in zip(words, times)
    ]


def transcript_from_cuts(path: Path) -> str:
    keep = json.loads(Path(path).read_text(encoding="utf-8"))["keep"]
    return " ".join(k["text"].strip() for k in keep if k["text"].strip())


# --- E/S (ffmpeg, torchaudio) ----------------------------------------------

def load_audio(path: Path):
    import numpy as np

    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, np.float32)


def align(audio_path: Path, text: str) -> list[dict]:
    import numpy as np
    import torch
    import torchaudio

    bundle = torchaudio.pipelines.VOXPOPULI_ASR_BASE_10K_FR
    labels = tuple(bundle.get_labels())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bundle.get_model().to(device).eval()

    words = display_words(text)
    ids, owner = build_targets(words, labels)
    if not ids:
        return []
    audio = load_audio(audio_path)
    wave = torch.from_numpy(audio.copy()).unsqueeze(0).to(device)
    with torch.inference_mode():
        emission, _ = model(wave)
        emission = torch.log_softmax(emission, dim=-1)
    if len(ids) > emission.shape[1]:
        raise ValueError(f"texte trop long pour l'audio ({len(ids)} lettres, {emission.shape[1]} trames) : "
                         "le texte de cuts.json ne correspond pas à cut.mp4")
    targets = torch.tensor([ids], dtype=torch.int32, device=device)
    path, scores = torchaudio.functional.forced_align(emission, targets, blank=0)
    spans = torchaudio.functional.merge_tokens(path[0].cpu(), scores[0].exp().cpu(), blank=0)
    frame_sec = wave.shape[1] / emission.shape[1] / SR
    times = word_times([(s.start, s.end) for s in spans], owner, len(words), frame_sec)
    db = frame_db(audio)
    times = snap_to_onsets(times, db, float(np.percentile(db, 10)) + ONSET_ABOVE_FLOOR_DB)
    return to_rows(words, close_gaps(lead(times)))


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    audio_path, cuts_path, out_path = (Path(a) for a in argv)
    text = transcript_from_cuts(cuts_path)
    if not text:
        print(f"aucun texte dans {cuts_path}", file=sys.stderr)
        return 1
    rows = align(audio_path, text)
    Path(out_path).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(rows)} mots calés : {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
