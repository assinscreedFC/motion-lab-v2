"""Dérush automatique d'une prise face caméra tournée phrase par phrase, ou par blocs.

Garde, pour chaque phrase du prompteur, la dernière bonne prise ; coupe les pauses, les « euh »
et ce qui est hors texte. Sortie : cuts.json (même format que work/cuts.json), derush.txt, cut.mp4.

Usage : python -I tools/derush.py <rush.mp4> <prompteur.txt> <dossier_sortie> [--no-render] [--reuse]
Le prompteur : le texte lu, une phrase par ligne (la ponctuation découpe aussi). Les balises de jeu ([pause], [monte]…)
sont retirées avant la comparaison ; après une phrase marquée [pause], un peu plus de silence est gardé.
Prompteur par blocs (une ligne vide entre deux blocs dits d'une traite) : une prise peut couvrir tout un bloc, et les
pauses naturelles entre deux morceaux qui se suivent dans le rush sont gardées (au plus PAUSE_NATURELLE_MAX).
Rush assemblé de plusieurs clips : rush/clips.json donne les jointures, devenues des coupes.
"""
import argparse
import difflib
import json
import math
import re
import subprocess
import sys
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

SR = 16000
SR_RENDU = 48000  # Hz du son de cut.mp4
RESYNC = "aresample=async=1:min_hard_comp=0.005:first_pts=0"  # son décodé calé sur ses horodatages
AUDIO_CACHE = "resync-v1"  # chunks.json transcrit sur le son resynchronisé ; un ancien cache est retranscrit
FPS = 30
SIZE = (1080, 1920)

# Détection de la parole (énergie)
FRAME = 0.02  # s
SPEECH_ABOVE_FLOOR_DB = 15.0
SILENT_MAX_DB = -50.0  # en dessous partout : aucun son utile
MIN_PAUSE = 0.45  # s : une pause plus courte reste dans la phrase
MIN_CHUNK = 0.25  # s : plus court = bruit, clic
# Transcription par morceaux : une phrase redite sans vraie pause serait fusionnée par Whisper
SUB_PAUSE = 0.15  # s
SUB_MIN_PIECE = 0.8  # s : morceau plus court recollé au suivant (Whisper invente sur trop court)

# Choix des prises
MATCH_MIN = 0.6  # ressemblance minimale avec une phrase du prompteur
MAX_MERGE_GAP = 4.0  # s : au-delà, deux morceaux ne forment plus une même phrase (faux départ retiré compris)
MAX_CHUNKS_PER_TAKE = 3
MAX_SENTENCES_PER_TAKE = 2
SCORE_SLACK = 0.15  # une prise plus récente gagne si elle ressemble au moins autant, à SCORE_SLACK près

# Faux départs : les mêmes RESTART_NGRAM mots redits au plus RESTART_MAX_GAP mots plus loin
RESTART_NGRAM = 3
RESTART_MAX_GAP = 10

# Tournage par blocs : une pause plus longue entre deux morceaux d'une même prise est une hésitation,
# raccourcie à ce maximum ; avant, toute pause tombait à PAD_IN + PAD_OUT et le débit voulu plus lent était perdu.
PAUSE_NATURELLE_MAX = 0.8  # s
# s de blanc après une fin de phrase pour couper un morceau. Sous PAD_OUT, l'attaque du mot suivant peut passer dans
# la marge si sa phrase est coupée ; à 0,2 s, une prise tronquée était reprise une prise tronquée : 0,1 gardé.
COUPE_PHRASE_MIN = 0.1
MOTS_REMPLACES_MAX = 3  # mots mal entendus remplacés d'un bloc par ceux du prompteur
BRIBE_JOINT = 0.3  # s : morceau de plage qui déborde sur le clip voisin à cause des marges, jeté

# Découpe fine
PAD_IN = 0.08  # s gardées avant la parole
PAD_OUT = 0.15  # s gardées après (fin de consonne)
MOTS_INVENTES = {"merci", "amen"}  # tournage par blocs : jamais dans un prompteur, inventés sur les blancs
FILLERS = {"euh", "heu", "euhm", "hum", "hmm", "bah", "ben"}
FILLER_CUT_MIN = 0.15  # s : un « euh » plus court reste
# Balises de jeu du prompteur : retirées avant la comparaison au texte dit
BALISE = re.compile(r"\[(pause|lent|vite|monte|descend|appuie|sourire)\]", re.IGNORECASE)
# Après une phrase marquée [pause] : silence gardé en plus des marges (0,23 s -> ~0,45 s),
PAUSE_GARDEE_EN_PLUS = 0.22  # s
MIN_SPAN = 0.05  # s
CALAGE_MAX = 0.4  # s : une borne de plage avance ou recule au plus de ça pour finir un mot coupé
CALME_CALAGE = 0.06  # s de son faible qui marquent la vraie fin (ou le vrai début) du mot
EDGE_FADE = 0.01  # s de fondu audio à chaque coupe (évite les clics)

WHISPER_PROMPT = "Euh, bon, alors euh, voilà."
# Phrases que Whisper invente sur les blancs (génériques de sous-titres de son corpus)
HALLUCINATION = re.compile(r"sous-titr|amara|merci d'avoir regard|abonnez-vous", re.IGNORECASE)
EDGE_TOLERANCE = 0.15  # s : un mot dont le milieu sort du morceau est inventé


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Chunk:
    start: float
    end: float
    words: list[Word]

    @property
    def text(self) -> str:
        return "".join(w.text for w in self.words).strip()


@dataclass(frozen=True)
class Take:
    chunks: list[Chunk]
    sentences: list[int]
    score: float


@dataclass(frozen=True)
class Rejected:
    chunk: Chunk
    reason: str
    score: float


@dataclass(frozen=True)
class _Candidate:
    first: int  # index du premier chunk
    last: int  # index du dernier chunk (inclus)
    sentence: int
    n_sentences: int
    score: float


# --- détection de la parole -------------------------------------------------

def detect_speech(
    audio: np.ndarray, sr: int, min_pause: float = MIN_PAUSE, min_chunk: float = MIN_CHUNK,
) -> list[tuple[float, float]]:
    """Plages de parole séparées par des pauses d'au moins min_pause."""
    hop = int(FRAME * sr)
    n = len(audio) // hop
    if n == 0:
        return []
    frames = audio[: n * hop].reshape(n, hop)
    db = 20 * np.log10(np.sqrt(np.mean(frames**2, axis=1)) + 1e-10)
    if db.max() < SILENT_MAX_DB:
        return []
    speech = db > np.percentile(db, 10) + SPEECH_ABOVE_FLOOR_DB

    spans: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and speech[j]:
            j += 1
        start, end = i * FRAME, j * FRAME
        if spans and start - spans[-1][1] < min_pause:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
        i = j
    return [(s, e) for s, e in spans if e - s >= min_chunk]


def pieces(span: tuple[float, float], sub_spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Découpe une plage aux petites pauses, en morceaux d'au moins SUB_MIN_PIECE."""
    s, e = span
    inner = [(max(a, s), min(b, e)) for a, b in sub_spans if b > s and a < e]
    if not inner:
        return [span]
    out: list[tuple[float, float]] = []
    for a, b in inner:
        if out and out[-1][1] - out[-1][0] < SUB_MIN_PIECE:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    if len(out) > 1 and out[-1][1] - out[-1][0] < SUB_MIN_PIECE:
        out[-2:] = [(out[-2][0], out[-1][1])]
    out[0] = (s, out[0][1])
    out[-1] = (out[-1][0], e)
    return out


# --- texte -----------------------------------------------------------------

def normalize(text: str) -> list[str]:
    """Mots en minuscules sans accents ni ponctuation ; « l'IA » donne ["l", "ia"]."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(c for c in plain if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", plain)


def sans_balises(script: str) -> str:
    """Retire les balises de jeu du prompteur ([pause], [monte]…) ; les retours à la ligne restent."""
    lines = (" ".join(BALISE.sub(" ", line).split()) for line in script.splitlines())
    return "\n".join(lines)


def pauses_voulues(script: str) -> set[int]:
    """Index des phrases suivies d'un [pause] (fin de phrase, ligne seule ou début de la phrase suivante)."""
    marque = "\n".join(BALISE.sub(lambda m: " ¶ " if m.group(1).lower() == "pause" else " ", line)
                       for line in script.splitlines())
    marque = re.sub(r"¶\s*([.!?…]+)", r"\1 ¶", marque)  # « Phrase [pause]. » : la pause suit la ponctuation
    pauses: set[int] = set()
    n = 0  # phrases déjà comptées
    for part in split_sentences(marque):
        if not part.replace("¶", "").strip():  # [pause] seul sur sa ligne
            if n:
                pauses.add(n - 1)
            continue
        if part.startswith("¶") and n:
            pauses.add(n - 1)
        if part.endswith("¶"):
            pauses.add(n)
        n += 1
    return pauses


def allonger_pauses(
    takes: list[Take], chunks: list[Chunk], pauses: set[int], joints: list[float] = (),
) -> tuple[list[Chunk], list[int]]:
    """Morceaux gardés, dans l'ordre ; après une phrase marquée [pause], on garde PAUSE_GARDEE_EN_PLUS de vrai silence
    du rush, jamais jusqu'au son suivant. `chunks` = TOUS les morceaux du rush, faux départs compris (leur son compte).
    Renvoie aussi les phrases dont la pause n'a pas pu être gardée (morceau qui finit sur un « euh »)."""
    starts = sorted(c.start for c in chunks)
    out: list[Chunk] = []
    ignorees: list[int] = []
    for t in takes:
        out.extend(t.chunks)
        if t.sentences[-1] not in pauses or not t.chunks:
            continue
        last = t.chunks[-1]
        if last.words and _is_filler(last.words[-1]):  # trim() couperait au dernier vrai mot : la pause serait perdue
            ignorees.append(t.sentences[-1])
            continue
        suivant = next((s for s in starts if s > last.end), math.inf)
        joint = min((j for j in joints if j > last.end), default=math.inf)  # jamais dans le clip suivant
        fin = min(last.end + PAUSE_GARDEE_EN_PLUS, suivant - PAD_OUT - PAD_IN, joint - PAD_OUT)  # trim() : + PAD_OUT
        if fin > last.end:
            out[-1] = replace(last, end=fin)
    return out, ignorees


def blocs(script: str) -> list[str]:
    """Blocs du prompteur, séparés par une ligne vide."""
    return [b for b in re.split(r"\n\s*\n", script) if b.strip()]


def taille_max_bloc(script: str) -> int:
    """Phrases du plus long bloc ; MAX_SENTENCES_PER_TAKE si le prompteur n'a qu'un bloc."""
    parts = blocs(script)
    if len(parts) < 2:
        return MAX_SENTENCES_PER_TAKE
    return max(MAX_SENTENCES_PER_TAKE, max(len(split_sentences(b)) for b in parts))


def pauses_naturelles(takes: list[Take], chunks: list[Chunk], joints: list[float]) -> list[Take]:
    """Garde le silence entre deux morceaux gardés qui se suivent dans le rush (rien d'autre entre eux, même clip),
    au plus PAUSE_NATURELLE_MAX. `chunks` = TOUS les morceaux du rush : le trou d'une prise coupée reste coupé."""
    starts = sorted(c.start for c in chunks)
    flat = [c for t in takes for c in t.chunks]
    out = list(flat)
    for k in range(len(flat) - 1):
        a, b = flat[k], flat[k + 1]
        suivant = next((s for s in starts if s > a.start), math.inf)
        if b.start != suivant or any(a.end < j < b.start for j in joints) or (a.words and _is_filler(a.words[-1])):
            continue
        fin = a.end + min(b.start - a.end, PAUSE_NATURELLE_MAX) - PAD_IN - PAD_OUT
        if fin > a.end:
            out[k] = replace(a, end=fin)
    rebuilt, k = [], 0
    for t in takes:
        rebuilt.append(replace(t, chunks=out[k:k + len(t.chunks)]))
        k += len(t.chunks)
    return rebuilt


def couper_aux_joints(spans: list[tuple[float, float]], joints: list[float]) -> list[tuple[float, float]]:
    """Une jointure de clips est une vraie coupe : plage séparée, bribe du clip voisin (marges) jetée."""
    out = []
    for s, e in spans:
        bornes = [s] + [j for j in joints if s < j < e] + [e]
        out += [(a, b) for a, b in zip(bornes, bornes[1:]) if b - a >= BRIBE_JOINT or len(bornes) == 2]
    return out


def lire_joints(rush: Path) -> list[float]:
    """Débuts des clips 2, 3… d'un rush assemblé (rush/clips.json de tools/trier_rushs.py), [] sinon."""
    fichier = Path(rush).parent / "clips.json"
    if not fichier.exists():
        return []
    return [c["debut"] for c in json.loads(fichier.read_text(encoding="utf-8"))[1:]]


def plage_valide(p: object) -> bool:
    """[c, d] en secondes, 0 <= c < d."""
    return (isinstance(p, (list, tuple)) and len(p) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in p) and 0 <= p[0] < p[1])


def plages_de_remplacement(brut: list) -> list[tuple[float, float]]:
    """« par » de retouches.json : une plage [c, d] ou une liste de plages, chacune avec 0 <= c < d."""
    plages = brut if brut and isinstance(brut[0], (list, tuple)) else [brut]
    if not all(plage_valide(p) for p in plages):
        raise ValueError(f"retouches.json : « par » invalide : {brut}")
    return [tuple(p) for p in plages]


def retoucher(spans: list[tuple[float, float]], retouches: dict) -> list[tuple[float, float]]:
    """Retouches à la main, gardées d'un dérush à l'autre (reels/<r>/retouches.json) :
    "retirer" : plages du rush à couper (bégaiement, parasite) ;
    "remplacer" : [{"de": [a, b], "par": [c, d]}] : la partie [a, b] gardée est remplacée, à sa place dans le montage,
    par [c, d] (prise plus ancienne meilleure, que le dérush ne reprend pas : il garde l'ordre du rush) ;
    "par" peut aussi être une liste de plages [[c, d], [e, f]] : une longue pause de la prise reprise retirée."""
    out = list(spans)
    for a, b in retouches.get("retirer", []):
        out = [p for s, e in out for p in ((s, min(e, a)), (max(s, b), e)) if p[1] - p[0] >= MIN_SPAN]
    for r in retouches.get("remplacer", []):
        if not plage_valide(r["de"]):
            raise ValueError(f"retouches.json : « de » invalide : {r['de']}")
        (a, b), brut = r["de"], r["par"]
        par = plages_de_remplacement(brut)
        if not any(s < b and e > a for s, e in out):
            raise ValueError(f"retouches.json : rien de gardé dans {a}-{b} à remplacer")
        suite, place = [], False
        for s, e in out:
            if e <= a or s >= b:
                suite.append((s, e))
                continue
            suite += [(s, a)] if a - s >= BRIBE_JOINT else []  # reste de la prise remplacée : un bout jeté
            suite += [] if place else par
            place = True
            suite += [(b, e)] if e - b >= BRIBE_JOINT else []
        out = suite
    return out


def lire_retouches(out_dir: Path) -> dict:
    """reels/<r>/retouches.json (à côté de work/), {} s'il n'existe pas."""
    fichier = Path(out_dir).parent / "retouches.json"
    return json.loads(fichier.read_text(encoding="utf-8")) if fichier.exists() else {}


def textes_du_prompteur(textes: list[str], script: str) -> list[str]:
    """Texte des plages repris du prompteur recalé (ce qui a été dit, bien écrit) : « cloud » -> « Claude »,
    « Tchadjepi » -> « ChatGPT ». Un mot dit hors prompteur (bégaiement) garde le texte de Whisper."""
    dits = [(k, mot) for k, t in enumerate(textes) for mot in t.split()]
    ecrits = sans_balises(script).split()
    cle = [" ".join(normalize(m)) for _, m in dits]
    sm = difflib.SequenceMatcher(None, cle, [" ".join(normalize(m)) for m in ecrits], autojunk=False)
    sortie: list[list[str]] = [[] for _ in textes]
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op in ("equal", "replace") and i2 - i1 == j2 - j1:  # mot pour mot : orthographe du prompteur
            for (k, _), mot in zip(dits[i1:i2], ecrits[j1:j2]):
                sortie[k].append(mot)
        elif op == "replace" and max(i2 - i1, j2 - j1) <= MOTS_REMPLACES_MAX and dits[i1][0] == dits[i2 - 1][0]:
            sortie[dits[i1][0]] += ecrits[j1:j2]  # « Tchad jepi » -> « ChatGPT », dans une même plage
        else:
            for k, mot in dits[i1:i2]:
                sortie[k].append(mot)
    return [" ".join(mots) for mots in sortie]


def split_sentences(script: str) -> list[str]:
    """Une phrase par ligne, puis découpe sur . ! ? …"""
    sentences = []
    for line in script.splitlines():
        for part in re.split(r"(?<=[.!?…])\s+", line.strip()):
            if part.strip():
                sentences.append(part.strip())
    return sentences


def similarity(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


# --- choix des prises ------------------------------------------------------

def _candidates(chunks: list[Chunk], sentences: list[str], max_sentences: int) -> list[_Candidate]:
    """Chaque suite de chunks proches, rattachée à la suite de phrases qui lui ressemble le plus."""
    sent_words = [normalize(s) for s in sentences]
    found = []
    for first in range(len(chunks)):
        for last in range(first, min(first + MAX_CHUNKS_PER_TAKE, len(chunks))):
            if last > first and chunks[last].start - chunks[last - 1].end > MAX_MERGE_GAP:
                break
            words = normalize(" ".join(c.text for c in chunks[first:last + 1]))
            best = None
            for i in range(len(sentences)):
                for k in range(1, max_sentences + 1):
                    if i + k > len(sentences):
                        break
                    target = [w for s in sent_words[i:i + k] for w in s]
                    score = similarity(words, target)
                    if best is None or score > best.score:
                        best = _Candidate(first, last, i, k, score)
            if best and best.score >= MATCH_MIN:
                found.append(best)
    # Une suite incluse dans une suite plus longue qui ressemble mieux aux mêmes phrases n'est qu'un morceau de prise.
    return [
        c for c in found
        if not any(
            d is not c and d.first <= c.first and c.last <= d.last and d.score > c.score
            and (d.sentence, d.n_sentences) == (c.sentence, c.n_sentences)
            for d in found
        )
    ]


def _bound(cands: list[_Candidate], sentence: int, n_sentences: int, after: int) -> int | None:
    """Début de la dernière prise de la phrase suivante qui en a une : la prise choisie doit finir avant."""
    for nxt in range(sentence, n_sentences):
        starts = [c.first for c in cands if c.sentence == nxt and c.first > after]
        if starts:
            return max(starts)
    return None


def select_takes(
    chunks: list[Chunk], sentences: list[str], max_sentences: int = MAX_SENTENCES_PER_TAKE,
) -> tuple[list[Take], list[Rejected]]:
    """Pour chaque phrase, la dernière bonne prise, dans l'ordre du prompteur."""
    cands = _candidates(chunks, sentences, max_sentences)
    kept: list[_Candidate] = []
    i, last_used = 0, -1
    while i < len(sentences):
        allowed = []
        for c in cands:
            if c.sentence != i or c.first <= last_used:
                continue
            bound = _bound(cands, i + c.n_sentences, len(sentences), last_used)
            if bound is None or c.last < bound:
                allowed.append(c)
        if not allowed:  # phrase suivante tournée avant la dernière prise de celle-ci : on ignore l'ordre
            allowed = [c for c in cands if c.sentence == i and c.first > last_used]
        if not allowed:
            i += 1
            continue
        # La dernière prise, mais pas une prise tronquée qui ressemble nettement moins que la meilleure.
        top = max(c.score for c in allowed)
        best = max((c for c in allowed if c.score >= top - SCORE_SLACK), key=lambda c: (c.first, c.score))
        kept.append(best)
        last_used = best.last
        i += best.n_sentences

    used = {j for c in kept for j in range(c.first, c.last + 1)}
    rejected = []
    for j, chunk in enumerate(chunks):
        if j in used:
            continue
        score = max((similarity(normalize(chunk.text), normalize(s)) for s in sentences), default=0.0)
        rejected.append(Rejected(chunk, "prise refaite" if score >= MATCH_MIN else "hors script", score))
    takes = [
        Take(chunks[c.first:c.last + 1], list(range(c.sentence, c.sentence + c.n_sentences)), c.score)
        for c in kept
    ]
    return takes, rejected


def missing_sentences(kept: list[Take], sentences: list[str]) -> list[int]:
    covered = {i for t in kept for i in t.sentences}
    return [i for i in range(len(sentences)) if i not in covered]


# --- faux départs ----------------------------------------------------------

def _count(gram: list[str], tokens: list[str]) -> int:
    return sum(tokens[i:i + len(gram)] == gram for i in range(len(tokens) - len(gram) + 1))


def retirer_mots_inventes(chunks: list[Chunk], script: str = "") -> list[Chunk]:
    """Retire les « Merci. » et « Amen. » que Whisper invente sur les silences entre deux
    prises (88 sur une série de 12 reels), sauf si le prompteur les contient.
    Un morceau qui commençait ou finissait dessus est raccourci à ses vrais mots ; un
    morceau qui n'avait que ça disparaît (il cacherait le silence entre deux prises aux pauses gardées)."""
    inventes = MOTS_INVENTES - set(normalize(script))
    out = []
    for c in chunks:
        mots = [w for w in c.words if " ".join(normalize(w.text)) not in inventes]
        if mots == c.words:
            out.append(c)
        elif mots:
            debut = c.start if mots[0] is c.words[0] else mots[0].start
            fin = c.end if mots[-1] is c.words[-1] else mots[-1].end
            out.append(Chunk(debut, fin, mots))
    return out


def fin_de_phrase(word: Word) -> bool:
    """Mot qui finit une phrase (. ! ?), pas des points de suspension (phrase abandonnée)."""
    text = word.text.strip()
    return bool(re.search(r"[.!?]$", text)) and not re.search(r"(\.\.\.|…)$", text)


def couper_aux_fins_de_phrase(chunks: list[Chunk]) -> list[Chunk]:
    """Tournage par blocs : un morceau de plusieurs phrases est coupé après chaque fin de phrase suivie d'un blanc
    d'au moins COUPE_PHRASE_MIN ; une phrase refaite plus tard remplace alors seulement cette phrase."""
    out = []
    for c in chunks:
        debut, mots = c.start, []
        for k, w in enumerate(c.words):
            mots.append(w)
            suivant = c.words[k + 1] if k + 1 < len(c.words) else None
            if suivant and fin_de_phrase(w) and suivant.start - w.end >= COUPE_PHRASE_MIN:
                out.append(Chunk(debut, w.end, mots))
                debut, mots = suivant.start, []
        out.append(Chunk(debut, c.end, mots))
    return out


def drop_restarts(chunks: list[Chunk], script: str = "") -> tuple[list[Chunk], list[list[Word]]]:
    """Retire les faux départs : « car si demain il est… car si demain il fait » garde la 2e reprise.

    Une répétition voulue (présente deux fois dans le prompteur, ex. « Si tu veux… Si tu veux… ») est gardée.
    """
    script_tokens = normalize(script)
    flat = [(ci, w) for ci, c in enumerate(chunks) for w in c.words]
    keys = [" ".join(normalize(w.text)) for _, w in flat]
    ends_sentence = [bool(re.search(r"[.!?…]$", w.text.strip())) for _, w in flat]
    removed: set[int] = set()
    groups: list[list[Word]] = []
    p = 0
    while p + RESTART_NGRAM <= len(keys):
        gram = keys[p:p + RESTART_NGRAM]
        if any(ends_sentence[p:p + RESTART_NGRAM - 1]):  # « IA. Si ton » : deux phrases, pas une reprise
            p += 1
            continue
        if _count(" ".join(gram).split(), script_tokens) >= 2:
            p += 1
            continue
        restart = next(
            (q for q in range(p + RESTART_NGRAM, min(p + RESTART_MAX_GAP + 1, len(keys) - RESTART_NGRAM + 1))
             if keys[q:q + RESTART_NGRAM] == gram),
            None,
        )
        # « …erreur catastrophique. Lemkin a fini par dire » : une phrase finie entre les deux n'est pas une reprise
        # ; « a demandé... quand il » reste une reprise, les points de suspension marquent l'abandon.
        if restart is None or any(fin_de_phrase(flat[i][1]) for i in range(p, restart - 1)):
            p += 1
            continue
        removed.update(range(p, restart))
        groups.append([flat[i][1] for i in range(p, restart)])
        p = restart
    if not removed:
        return list(chunks), []

    rebuilt, g = [], 0
    for c in chunks:
        run: list[Word] = []
        runs: list[tuple[int, int, list[Word]]] = []
        first_k = 0
        for k, w in enumerate(c.words):
            if g + k in removed:
                if run:
                    runs.append((first_k, k - 1, run))
                run = []
            else:
                if not run:
                    first_k = k
                run = run + [w]
        if run:
            runs.append((first_k, len(c.words) - 1, run))
        for a, b, words in runs:
            start = c.start if a == 0 else words[0].start
            end = c.end if b == len(c.words) - 1 else words[-1].end
            rebuilt.append(Chunk(start, end, words))
        g += len(c.words)
    return rebuilt, groups


# --- découpe fine ----------------------------------------------------------

def _is_filler(word: Word) -> bool:
    return " ".join(normalize(word.text)) in FILLERS


def _chunk_spans(chunk: Chunk) -> list[tuple[float, float]]:
    real = [k for k, w in enumerate(chunk.words) if not _is_filler(w)]
    if not real:
        return []
    first, last = real[0], real[-1]
    start = chunk.start if first == 0 else chunk.words[first].start
    end = chunk.end if last == len(chunk.words) - 1 else chunk.words[last].end
    spans, cur = [], start - PAD_IN
    for k in range(first + 1, last):
        w = chunk.words[k]
        if _is_filler(w) and w.end - w.start >= FILLER_CUT_MIN:
            spans.append((cur, min(chunk.words[k - 1].end + PAD_OUT, w.start)))
            cur = max(w.end, chunk.words[k + 1].start - PAD_IN)
    spans.append((cur, end + PAD_OUT))
    return spans


def trim(chunks: list[Chunk]) -> list[tuple[float, float]]:
    """Plages à garder : bords de parole + marges, « euh » longs retirés, chevauchements fusionnés."""
    spans = sorted(s for c in chunks for s in _chunk_spans(c))
    merged: list[tuple[float, float]] = []
    for s, e in spans:
        s = max(0.0, s)
        if e - s < MIN_SPAN:  # deux « euh » collés : plage vide
            continue
        if merged and s <= merged[-1][1] + 1e-6:  # pause naturelle remplie : plages bout à bout
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


# --- sortie ----------------------------------------------------------------

def write_cuts(path: Path, source: str, spans: list[tuple[float, float]], texts: list[str]) -> None:
    keep = [{"start": round(s, 3), "end": round(e, 3), "text": t} for (s, e), t in zip(spans, texts)]
    data = {"source": source, "fps": FPS, "version": 1, "keep": keep}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def report(
    kept: list[Take], rejected: list[Rejected], missing: list[int], sentences: list[str],
    restarts: list[list[Word]] | None = None,
) -> str:
    rows = []
    for g in restarts or []:
        rows.append((g[0].start, (f"COUPÉ   {g[0].start:7.2f}-{g[-1].end:7.2f}  "
                                  f"faux départ : {''.join(w.text for w in g).strip()}")))
    for t in kept:
        rows.append((t.chunks[0].start, (f"GARDÉ   {t.chunks[0].start:7.2f}-{t.chunks[-1].end:7.2f}  "
                                         f"({t.score:.2f})  {' '.join(c.text for c in t.chunks)}")))
    for r in rejected:
        rows.append((r.chunk.start, (f"COUPÉ   {r.chunk.start:7.2f}-{r.chunk.end:7.2f}  "
                                     f"({r.score:.2f})  {r.reason} : {r.chunk.text or '(rien de compris)'}")))
    lines = [line for _, line in sorted(rows)]
    for i in missing:
        lines.append(f"MANQUE  phrase {i + 1} : {sentences[i]}")
    return "\n".join(lines)


def span_texts(spans: list[tuple[float, float]], chunks: list[Chunk], sans_debris: bool = False) -> list[str]:
    words = [w for c in chunks for w in c.words if not _is_filler(w)]
    if sans_debris:  # tournage par blocs : mot de durée nulle = débris de Whisper (« C » de « C'est » inventé)
        words = [w for w in words if w.end > w.start]
    return ["".join(w.text for w in words if s <= (w.start + w.end) / 2 < e).strip() for s, e in spans]


def caler_sur_le_son(
    spans: list[tuple[float, float]], audio: np.ndarray, joints: list[float],
) -> list[tuple[float, float]]:
    """Bornes calées sur l'onde : Whisper place parfois la fin d'un mot 0,2-0,3 s trop tôt, plus que PAD_OUT
    (« plaisir », « IP » coupés). Une borne qui tombe dans le son va jusqu'au calme, au plus CALAGE_MAX ;
    sans calme trouvé, elle ne bouge pas. Jamais au-delà d'une jointure ni sur une autre plage gardée."""
    hop = int(FRAME * SR)
    n = len(audio) // hop
    if n == 0:
        return list(spans)
    db = 20 * np.log10(np.sqrt(np.mean(audio[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-10)
    son = db > np.percentile(db, 10) + SPEECH_ABOVE_FLOOR_DB
    calme = max(1, round(CALME_CALAGE / FRAME))
    pas_max = round(CALAGE_MAX / FRAME)

    def dans_le_son(i: int) -> bool:
        return bool(son[max(0, i - 1):min(n, i + 1)].any())

    def marge(j: int, sens: int) -> float:
        """PAD_IN pris dans le calme seulement : jamais sur le son qui reprend (mot suivant, faux départ)."""
        k = 0
        while k * FRAME < PAD_IN:
            idx = j + k if sens > 0 else j - k - 1
            if not 0 <= idx < n or son[idx]:
                break
            k += 1
        return k * FRAME

    def premier_calme(i: int, sens: int) -> int | None:
        for k in range(pas_max):
            j = i + sens * k
            fenetre = son[j:j + calme] if sens > 0 else son[max(0, j - calme):j]
            if 0 <= j <= n and len(fenetre) == calme and not fenetre.any():
                return j
        return None

    fins = []
    for _, e in spans:  # les fins d'abord, bornées par les débuts d'origine
        j = premier_calme(round(e / FRAME), 1) if dans_le_son(round(e / FRAME)) else None
        bornes = [x for x in [*joints, *(a for a, _ in spans)] if x >= e - 1e-6]
        fins.append(max(e, min([j * FRAME + marge(j, 1), *bornes])) if j is not None else e)
    out = []
    for (s, _), fin in zip(spans, fins):  # puis les débuts, bornés par les nouvelles fins : aucun chevauchement
        j = premier_calme(round(s / FRAME), -1) if dans_le_son(round(s / FRAME)) else None
        bornes = [x for x in [*joints, *(f for (a, _), f in zip(spans, fins) if a < s)] if x <= s + 1e-6]
        debut = min(s, max([j * FRAME - marge(j, -1), *bornes])) if j is not None else s
        out.append((max(debut, 0.0), fin))
    return out


def sans_plage_muette_aux_joints(
    spans: list[tuple[float, float]], textes: list[str], joints: list[float],
) -> tuple[list[tuple[float, float]], list[str]]:
    """Retire une plage sans aucun mot qui touche une jointure (silence d'un début ou d'une fin de clip) ou qui dure
    moins de BRIBE_JOINT (reste d'une prise remplacée par retouches.json : flash de l'ancienne prise)."""
    garde = [k for k, ((s, e), t) in enumerate(zip(spans, textes))
             if t or (e - s >= BRIBE_JOINT and not any(abs(s - j) < 1e-3 or abs(e - j) < 1e-3 for j in joints))]
    return [spans[k] for k in garde], [textes[k] for k in garde]


def clean_words(segments: list[tuple[str, list[Word]]], start: float, end: float) -> list[Word]:
    """Retire les segments inventés et les mots hors du morceau [start, end]."""
    words = [w for text, ws in segments if not HALLUCINATION.search(text) for w in ws]
    return [
        w for w in words
        if start - EDGE_TOLERANCE <= (w.start + w.end) / 2 <= end + EDGE_TOLERANCE
    ]


def signature_rush(src: Path) -> dict:
    """Taille et date du rush : un fichier remplacé sous le même chemin invalide le cache."""
    st = Path(src).stat()
    return {"taille": st.st_size, "mtime_ns": st.st_mtime_ns}


def save_chunks(path: Path, chunks: list[Chunk], source: str, signature: dict) -> None:
    data = {
        "source": source,
        "signature": signature,
        "audio": AUDIO_CACHE,
        "chunks": [
            {"start": c.start, "end": c.end, "words": [[w.start, w.end, w.text] for w in c.words]} for c in chunks
        ],
    }
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def load_chunks(path: Path, source: str, signature: dict) -> list[Chunk] | None:
    """Transcription en cache, ou None si absente, faite sur un autre rush ou sur une autre version du fichier
    (un cache sans signature est périmé)."""
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("source") != source or data.get("signature") != signature or data.get("audio") != AUDIO_CACHE:
        return None
    return [Chunk(c["start"], c["end"], [Word(*w) for w in c["words"]]) for c in data["chunks"]]


# --- E/S (ffmpeg, Whisper) -------------------------------------------------

def load_audio(path: Path) -> np.ndarray:
    """Audio mono 16 kHz en float32, calé sur les horodatages : dans un rush de clips collés (concat -c copy), le
    son décodé d'un bloc gardait l'amorce AAC de chaque clip et prenait ~60 ms d'avance par jointure, jusqu'à 1 s en
    fin de rush, alors que le rendu (-ss) suit les horodatages."""
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-af", RESYNC, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(out.stdout, np.float32)


def transcribe_chunks(audio: np.ndarray, spans: list[tuple[float, float]], script: str) -> list[Chunk]:
    """Chaque morceau transcrit seul : Whisper ne fusionne pas deux prises de la même phrase.

    Le texte du prompteur sert d'invite : les morceaux courts gardent le vocabulaire du reel.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # lancé avec -I : tools/ n'est pas dans le path
    from transcribe import COMPUTE, DEVICE, LANGUAGE, MODEL, add_cuda_dlls

    add_cuda_dlls()
    from faster_whisper import WhisperModel

    model = WhisperModel(MODEL, device=DEVICE, compute_type=COMPUTE)
    sub_spans = detect_speech(audio, SR, SUB_PAUSE, 0.0)
    chunks = []
    for span in spans:
        words = []
        for s, e in pieces(span, sub_spans):
            offset = max(0.0, s - 0.1)
            clip = audio[int(offset * SR):int((e + 0.1) * SR)]
            segments, _ = model.transcribe(
                clip, language=LANGUAGE, word_timestamps=True, vad_filter=False, beam_size=5,
                initial_prompt=f"{WHISPER_PROMPT} {script}", condition_on_previous_text=False,
            )
            found = [
                (seg.text, [Word(offset + w.start, offset + w.end, w.word) for w in seg.words]) for seg in segments
            ]
            words += clean_words(found, s, e)
        chunks.append(Chunk(span[0], span[1], words))
    return chunks


# Tournage en HDR (HEVC 10 bits, BT.2020 HLG). Réétiqueté en BT.709 sans conversion, la peau sortait
# pâle et désaturée ; hable sans désaturation garde la peau mate (comparé à des reels en SDR),
# mobius la rendait orange.
# Converti après la réduction en 1080x1920 : 16 fois moins d'images à traiter en virgule flottante.
TRANSFERTS_HDR = {"arib-std-b67", "smpte2084"}


def filtre_couleur(transfert: str) -> str:
    """Suite du filtre vidéo qui ramène un rush HDR en SDR BT.709 ; vide pour un rush déjà SDR."""
    if transfert not in TRANSFERTS_HDR:
        return ""
    return (f",zscale=tin={transfert}:min=bt2020nc:pin=bt2020:rin=tv:t=linear:npl=203,format=gbrpf32le,"
            "zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def etiquettes_couleur(transfert: str) -> list[str]:
    """Étiquettes BT.709 à écrire sur une vidéo convertie : sans elles, elle reste déclarée HLG et Maxine la refuse."""
    if transfert not in TRANSFERTS_HDR:
        return []
    return ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]


def transfert_couleur(src: Path) -> str:
    """Courbe de transfert déclarée par la 1re piste vidéo (« arib-std-b67 » pour du HLG), vide si absente."""
    try:
        return subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
             "-of", "csv=p=0", str(src)], capture_output=True, text=True, check=True).stdout.strip().split(",")[0]
    except subprocess.CalledProcessError as err:
        raise RuntimeError(f"ffprobe ne lit pas la couleur de {src} : {err.stderr.strip()}") from err


def render(src: Path, spans: list[tuple[float, float]], out: Path, size: tuple[int, int] = SIZE) -> None:
    """Assemble les plages en une vidéo verticale à FPS i/s, voix à -16 LUFS.

    Deux passes : chaque plage est extraite seule (recherche directe dans le rush), en 1080p, puis les
    morceaux sont mis bout à bout. Un seul graphe sur tout le rush 4K gardait en mémoire les images d'une plage placée
    plus tôt dans le montage que dans le rush (retouches.json « remplacer »), et un rush assemblé dure jusqu'à 16 min.
    """
    w, h = size
    out = Path(out)
    fin_rush = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
        capture_output=True, text=True, check=True).stdout)
    transfert = transfert_couleur(src)
    couleur, etiquettes = filtre_couleur(transfert), etiquettes_couleur(transfert)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="rendu-") as tmp:
        morceaux = []
        for k, (s, e) in enumerate(spans):
            e = min(e, fin_rush)  # PAD_OUT en toute fin de rush : pas d'images à inventer
            d = max(1, round((e - s) * FPS)) / FPS  # durée en images entières : pas de décalage image/son cumulé
            morceau = Path(tmp) / f"p{k:03d}.mov"  # mov : horodatage exact (mkv : à la ms, images perdues au concat)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.3f}", "-t", f"{d:.4f}", "-i", str(src),
                 "-vf", f"fps={FPS},scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
                        # n images, jamais n-1
                        f"crop={w}:{h},setsar=1{couleur},tpad=stop_mode=clone:stop_duration=0.2",
                 # Canal gauche seul, copié des deux côtés : à droite, la piste de sécurité du micro DJI (-6 dB).
                 "-af", f"pan=stereo|c0=c0|c1=c0,aresample={SR_RENDU},apad,atrim=end_sample={round(d * SR_RENDU)},"
                        f"afade=t=in:d={EDGE_FADE},afade=t=out:st={max(0.0, d - EDGE_FADE):.4f}:d={EDGE_FADE}",
                 "-frames:v", str(round(d * FPS)), "-c:v", "libx264", "-crf", "10", "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", *etiquettes, "-c:a", "pcm_s16le", str(morceau)],
                check=True,
            )
            morceaux.append(morceau)
        # Image et son mis bout à bout séparément, sans réencodage : le filtre concat et le concat des fichiers
        # complets perdaient 1 à 2 images aux jointures, le son finissait alors après l'image.
        liste = Path(tmp) / "liste.txt"
        liste.write_text("".join(f"file '{m.resolve().as_posix()}'\n" for m in morceaux), encoding="utf-8")
        image, son = Path(tmp) / "image.mp4", Path(tmp) / "son.wav"
        for piste, sortie in (("0:v", image), ("0:a", son)):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(liste),
                            "-map", piste, "-c", "copy", str(sortie)], check=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(image), "-i", str(son), "-map", "0:v", "-map", "1:a",
             "-af", f"loudnorm=I=-16:TP=-1.5:LRA=11,aresample={SR_RENDU}", "-c:v", "libx264", "-crf", "16",
             "-preset", "medium", "-pix_fmt", "yuv420p", *etiquettes, "-c:a", "aac", "-b:a", "192k", str(out)],
            check=True,
        )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("rush", type=Path)
    parser.add_argument("prompteur", type=Path)
    parser.add_argument("sortie", type=Path)
    parser.add_argument("--no-render", action="store_true", help="ne pas rendre cut.mp4")
    parser.add_argument("--reuse", action="store_true", help="reprendre la transcription de <sortie>/chunks.json")
    args = parser.parse_args(argv)
    src, script_path, out_dir = args.rush, args.prompteur, args.sortie
    out_dir.mkdir(parents=True, exist_ok=True)
    script_balise = script_path.read_text(encoding="utf-8")
    script = sans_balises(script_balise)
    sentences = split_sentences(script)
    if not sentences:
        print(f"prompteur vide : {script_path}", file=sys.stderr)
        return 1

    cache = out_dir / "chunks.json"
    source, signature = src.resolve().as_posix(), signature_rush(src)
    chunks = load_chunks(cache, source, signature) if args.reuse else None
    audio = None
    if chunks is None:
        audio = load_audio(src)
        chunks = transcribe_chunks(audio, detect_speech(audio, SR), " ".join(sentences))
        save_chunks(cache, chunks, source, signature)
    # Avant le choix des prises : un faux départ fausserait la ressemblance avec la phrase.
    par_blocs = len(blocs(script)) > 1
    if par_blocs:
        chunks = couper_aux_fins_de_phrase(retirer_mots_inventes(chunks, script))
    tous_les_morceaux = chunks  # faux départs compris : une pause gardée ne doit pas mordre sur leur son
    chunks, restarts = drop_restarts(chunks, script)
    joints = lire_joints(src)
    kept, rejected = select_takes(chunks, sentences, taille_max_bloc(script))
    missing = missing_sentences(kept, sentences)
    prises = pauses_naturelles(kept, tous_les_morceaux, joints) if par_blocs else kept
    kept_chunks, pauses_perdues = allonger_pauses(prises, tous_les_morceaux, pauses_voulues(script_balise), joints)
    try:
        spans = retoucher(couper_aux_joints(trim(kept_chunks), joints), lire_retouches(out_dir))
    except (ValueError, KeyError, TypeError) as err:  # JSONDecodeError est une ValueError
        print(f"retouches.json invalide ({out_dir.parent / 'retouches.json'}) : {err!r}", file=sys.stderr)
        return 1
    bornes_whisper = spans  # le texte se lit sur ces bornes : le calage n'ajoute que la fin d'un son, pas un mot
    if par_blocs:  # après les retouches : un « retirer » posé sur les temps de Whisper mordait aussi le mot
        spans = caler_sur_le_son(spans, audio if audio is not None else load_audio(src), joints)

    if par_blocs:  # une plage de retouches.json n'est dans aucune prise gardée : mots cherchés partout
        spans, textes = sans_plage_muette_aux_joints(
            spans, span_texts(bornes_whisper, tous_les_morceaux, True), joints)
    else:
        textes = span_texts(spans, kept_chunks)
    if par_blocs:
        textes = textes_du_prompteur(textes, script)
    write_cuts(out_dir / "cuts.json", src.as_posix(), spans, textes)
    text = report(kept, rejected, missing, sentences, restarts)
    if pauses_perdues:
        text += "\n[pause] non gardée (la prise finit sur un « euh ») après : " + " | ".join(
            sentences[i] for i in pauses_perdues)
    (out_dir / "derush.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n{len(spans)} plages, {sum(e - s for s, e in spans):.1f} s gardées")
    if not args.no_render and spans:
        render(src, spans, out_dir / "cut.mp4")
        print(f"vidéo : {out_dir / 'cut.mp4'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
