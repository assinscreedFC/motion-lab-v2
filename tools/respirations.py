"""Baisse les respirations entre les mots d'une voix, sans couper : la durée et la synchro ne changent pas.

Usage : python -I tools/respirations.py <voix.wav> <words.ts> <sortie.wav> [--extra a-b,...]
Un blanc = zone hors de tout mot (words.ts + --extra, ex. des mots absents des sous-titres), marges comprises.
"""
import json
import re
import sys
import wave

import numpy as np

MARGE = 0.04  # s laissées autour de chaque mot (attaque, fin de consonne)
BLANC_MIN = 0.12  # s : en dessous, on ne touche pas
BAISSE_DB = -24.0
FONDU = 0.025  # s


def lire_mots(path: str) -> list[tuple[float, float]]:
    with open(path, encoding="utf-8") as f:
        src = f.read()
    mots = json.loads(re.search(r"=\s*(\[.*\]);", src, re.S).group(1))
    return [(m["startMs"] / 1000, m["endMs"] / 1000) for m in mots]


def gain(n: int, sr: int, mots: list[tuple[float, float]]) -> tuple[np.ndarray, list[tuple[float, float]]]:
    occupe = np.zeros(n, bool)
    for s, e in mots:
        occupe[max(0, int((s - MARGE) * sr)):int((e + MARGE) * sr)] = True
    g = np.ones(n, np.float32)
    # plages libres [i, j) lues d'un coup sur les changements d'état, au lieu d'une boucle par échantillon
    bords = np.flatnonzero(np.diff(np.concatenate(([True], occupe, [True])).astype(np.int8)))
    blancs = []
    for i, j in zip(bords[::2], bords[1::2]):
        if (j - i) / sr >= BLANC_MIN:
            blancs.append((i / sr, j / sr))
            g[i:j] = 10 ** (BAISSE_DB / 20)
    # fondus : lissage du gain sur FONDU, bords prolongés (un remplissage par zéros baisserait début et fin)
    k = int(FONDU * sr)
    if k > 1:
        g = np.convolve(np.pad(g, (k // 2, k - 1 - k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    return g.astype(np.float32), blancs


def main() -> None:
    voix, mots_ts, sortie = sys.argv[1:4]
    extra = []
    if "--extra" in sys.argv:
        for p in sys.argv[sys.argv.index("--extra") + 1].split(","):
            a, b = p.split("-")
            extra.append((float(a), float(b)))
    w = wave.open(voix)
    sr, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
    if sw != 2:
        sys.exit(f"wav 16 bits attendu, reçu {8 * sw} bits")
    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(np.float32)
    g, blancs = gain(len(a), sr, lire_mots(mots_ts) + extra)
    out = np.clip(a * g[:, None], -32768, 32767).astype(np.int16)
    o = wave.open(sortie, "wb")
    o.setnchannels(ch)
    o.setsampwidth(2)
    o.setframerate(sr)
    o.writeframes(out.tobytes())
    o.close()
    for s, e in blancs:
        print(f"baissé {s:6.2f} -> {e:6.2f}")


if __name__ == "__main__":
    main()
