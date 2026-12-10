"""Verrou du rendu Remotion, partagé par assemble.py et scene_remotion.py : un seul rendu à la fois.

Le fichier contient le PID du détenteur. Celui qui attend retire le verrou dès que ce processus est mort
(un rendu tué laisse son verrou et bloque la file) ou quand le verrou a plus de PERIME_MAX secondes (PID réutilisé
par un autre processus). Attendre ici remplace les boucles d'attente en arrière-plan.
"""
import ctypes
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

CHEMIN = Path(os.environ.get("MOTION_LAB_STUDIO", Path(__file__).resolve().parent.parent / "studio")) / ".rendu.lock"
PERIME_MAX = 3 * 3600  # s : aucun rendu ne dure autant
PAS = 3  # s entre deux essais
_STILL_ACTIVE = 259
_ACCES_REFUSE = 5
_QUERY_LIMITED_INFORMATION = 0x1000


def processus_vivant(pid: int) -> bool:
    """Vrai si le processus `pid` tourne encore. Sous Windows, jamais os.kill : le signal 0 y est CTRL_C_EVENT."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        poignee = k32.OpenProcess(_QUERY_LIMITED_INFORMATION, False, pid)
        if not poignee:
            return ctypes.get_last_error() == _ACCES_REFUSE  # il existe, mais appartient à un autre compte
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(poignee, ctypes.byref(code))) and code.value == _STILL_ACTIVE
        finally:
            k32.CloseHandle(poignee)
    try:
        os.kill(pid, 0)  # POSIX : test d'existence, n'envoie rien
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _tuer_arbre(proc: subprocess.Popen) -> None:
    """Tue le processus lancé et ses descendants (sous Windows npx.cmd -> cmd -> node -> chrome survivent à kill)."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=30)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # groupe créé par lancer_rendu (start_new_session)
        except OSError:
            pass  # déjà terminé
    try:
        proc.kill()
    except OSError:
        pass  # déjà terminé


def lancer_rendu(cmd: list[str], cwd: Path | None, delai: float) -> None:
    """Lance `cmd` (Remotion) et attend au plus `delai` s ; à l'expiration, tue l'arbre du seul processus lancé
    puis relève TimeoutExpired. Code de sortie non nul : CalledProcessError."""
    # POSIX : nouvelle session, pour tuer tout le groupe (node, chrome) d'un coup
    with subprocess.Popen(cmd, cwd=cwd, start_new_session=sys.platform != "win32") as proc:
        try:
            code = proc.wait(timeout=delai)
        except BaseException:  # délai, Ctrl-C : aucun descendant orphelin
            _tuer_arbre(proc)
            raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def detenteur(chemin: Path) -> int | None:
    """PID écrit dans le verrou, ou None (absent, vide pendant sa création, illisible)."""
    try:
        texte = chemin.read_text(encoding="ascii").strip()
    except (FileNotFoundError, UnicodeDecodeError):
        return None
    return int(texte) if texte.isdigit() else None


def abandonne(chemin: Path) -> bool:
    try:
        age = time.time() - chemin.stat().st_mtime
    except FileNotFoundError:
        return False
    pid = detenteur(chemin)
    return age > PERIME_MAX or (pid is not None and not processus_vivant(pid))


def retirer_abandonne(chemin: Path) -> bool:
    """Retire un verrou abandonné. Le renommage atomique désigne un seul gagnant quand plusieurs attendants
    le jugent mort ; il relit alors le PID dans le fichier pris et le remet en place s'il n'était pas mort
    (un autre rendu l'avait repris entre-temps). Vrai si le verrou a été supprimé."""
    pris = chemin.with_name(chemin.name + f".mort.{os.getpid()}")
    try:
        os.replace(chemin, pris)
    except FileNotFoundError:
        return False  # un autre attendant l'a pris avant nous
    try:
        if abandonne(pris):
            print(f"verrou de rendu abandonné (PID {detenteur(pris)}) : retiré", file=sys.stderr)
            return True
        try:
            os.link(pris, chemin)  # fenêtre restante : si un 3e processus crée le verrou entre-temps, il garde le sien
        except OSError:
            pass  # FileExistsError (verrou déjà recréé) ou lien dur impossible : le verrou pris n'est pas rétabli
        return False
    finally:
        pris.unlink(missing_ok=True)


@contextmanager
def verrou(chemin: Path = CHEMIN, attente_max: float | None = None) -> Iterator[None]:
    """Attend son tour (sans limite si `attente_max` est None), puis tient le verrou pendant le bloc."""
    debut, annonce = time.time(), False
    while True:
        if abandonne(chemin):
            retirer_abandonne(chemin)
        try:
            fd = os.open(chemin, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if attente_max is not None and time.time() - debut > attente_max:
                raise TimeoutError(f"rendu occupé depuis plus de {attente_max} s ({chemin})") from None
            if not annonce:
                print(f"un autre rendu tourne (PID {detenteur(chemin)}) : j'attends mon tour", file=sys.stderr)
                annonce = True
            time.sleep(PAS)
    moi = str(os.getpid())
    try:
        os.write(fd, moi.encode())
        os.close(fd)
        yield
    finally:
        if detenteur(chemin) == int(moi):  # retiré puis repris par un autre : il n'est plus à nous
            chemin.unlink(missing_ok=True)
