import os
import subprocess
import sys
import threading
import time

import pytest
import verrou_rendu as vr


def test_processus_vivant_reconnait_le_processus_courant():
    assert vr.processus_vivant(os.getpid())
    assert not vr.processus_vivant(0)


def test_processus_mort_apres_sa_fin():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert not vr.processus_vivant(p.pid)


def test_verrou_d_un_processus_vivant_fait_attendre(tmp_path):
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(os.getpid()))
    with pytest.raises(TimeoutError):
        with vr.verrou(chemin, attente_max=0):
            pass
    assert chemin.exists()


def test_verrou_d_un_processus_mort_est_retire(tmp_path):
    """un rendu tué a laissé son verrou, la file est restée bloquée 2 h."""
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(p.pid))
    with vr.verrou(chemin, attente_max=0):
        assert chemin.read_text() == str(os.getpid())
    assert not chemin.exists()


def test_verrou_trop_vieux_est_retire_meme_si_le_pid_vit(tmp_path):
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(os.getpid()))
    vieux = time.time() - vr.PERIME_MAX - 10
    os.utime(chemin, (vieux, vieux))
    with vr.verrou(chemin, attente_max=0):
        assert chemin.exists()
    assert not chemin.exists()


def test_verrou_vide_en_cours_de_creation_n_est_pas_retire(tmp_path):
    chemin = tmp_path / "v.lock"
    chemin.write_text("")
    assert not vr.abandonne(chemin)


def test_verrou_repris_par_un_autre_n_est_pas_supprime(tmp_path):
    chemin = tmp_path / "v.lock"
    with vr.verrou(chemin, attente_max=0):
        chemin.write_text("999999")
    assert chemin.read_text() == "999999"


def test_verrou_attend_la_fin_du_detenteur(tmp_path):
    """assemble.py attend son tour au lieu d'échouer (« un autre rendu tourne »)."""
    chemin = tmp_path / "v.lock"
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(4)"])
    threading.Thread(target=p.wait, daemon=True).start()  # POSIX : sans wait, enfant zombie = « vivant »
    chemin.write_text(str(p.pid))
    debut = time.time()
    with vr.verrou(chemin, attente_max=30):
        assert p.poll() is not None
    assert time.time() - debut >= 3


def _pid_mort():
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_deux_attendants_sur_un_verrou_abandonne_un_seul_le_retire(tmp_path):
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(_pid_mort()))
    assert vr.retirer_abandonne(chemin) is True   # le premier attendant prend et supprime
    assert vr.retirer_abandonne(chemin) is False  # le second ne trouve plus rien : il retente normalement
    assert list(tmp_path.iterdir()) == []


def test_attendant_en_retard_ne_supprime_pas_le_verrou_neuf_d_un_autre(tmp_path):
    """Il avait jugé l'ancien verrou mort ; entre-temps un autre rendu a pris le verrou : on le remet en place."""
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(os.getpid()))  # verrou neuf, détenteur vivant
    assert vr.retirer_abandonne(chemin) is False
    assert chemin.read_text() == str(os.getpid())
    assert list(tmp_path.iterdir()) == [chemin]


class _FauxPopen:
    """Processus qui ne finit jamais : wait() dépasse le délai, puis rend la main après le kill."""
    instances = []

    def __init__(self, cmd, **kw):
        self.pid, self.tue, self.cmd = 4242, False, cmd
        _FauxPopen.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def wait(self, timeout=None):
        if timeout is not None and not self.tue:
            raise subprocess.TimeoutExpired(self.cmd, timeout)
        return 0

    def kill(self):
        self.tue = True


def test_rendu_bloque_sous_windows_tue_l_arbre_du_processus_lance(monkeypatch):
    _FauxPopen.instances = []
    appels = []
    monkeypatch.setattr(vr.subprocess, "Popen", _FauxPopen)
    monkeypatch.setattr(vr.subprocess, "run", lambda cmd, **kw: appels.append(cmd))
    monkeypatch.setattr(vr.sys, "platform", "win32")
    with pytest.raises(subprocess.TimeoutExpired):
        vr.lancer_rendu(["npx", "remotion"], cwd=None, delai=1)
    assert appels == [["taskkill", "/T", "/F", "/PID", "4242"]]


def test_rendu_bloque_ailleurs_tue_le_groupe_du_processus(monkeypatch):
    _FauxPopen.instances = []
    groupes = []
    monkeypatch.setattr(vr.subprocess, "Popen", _FauxPopen)
    monkeypatch.setattr(vr.sys, "platform", "linux")
    monkeypatch.setattr(vr.os, "killpg", lambda pid, sig: groupes.append((pid, sig)), raising=False)
    monkeypatch.setattr(vr.signal, "SIGKILL", 9, raising=False)
    with pytest.raises(subprocess.TimeoutExpired):
        vr.lancer_rendu(["npx"], cwd=None, delai=1)
    assert _FauxPopen.instances[0].tue and groupes == [(4242, 9)]


@pytest.mark.skipif(sys.platform == "win32", reason="groupe de processus POSIX")
def test_rendu_bloque_tue_aussi_les_petits_enfants(tmp_path):
    fichier = tmp_path / "pid"
    code = ("import subprocess, sys, time; "
            "e = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(fichier)!r}, 'w').write(str(e.pid)); time.sleep(60)")
    with pytest.raises(subprocess.TimeoutExpired):
        vr.lancer_rendu([sys.executable, "-c", code], cwd=tmp_path, delai=3)
    petit_enfant = int(fichier.read_text())
    fin = time.time() + 5
    while vr.processus_vivant(petit_enfant) and time.time() < fin:
        time.sleep(0.1)
    assert not vr.processus_vivant(petit_enfant)


def test_rendu_en_echec_leve_calledprocesserror(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        vr.lancer_rendu([sys.executable, "-c", "raise SystemExit(3)"], cwd=tmp_path, delai=30)
    vr.lancer_rendu([sys.executable, "-c", "pass"], cwd=tmp_path, delai=30)


def test_verrou_vivant_pris_par_erreur_ne_laisse_aucun_fichier_mort_si_le_lien_echoue(tmp_path, monkeypatch):
    chemin = tmp_path / "v.lock"
    chemin.write_text(str(os.getpid()))

    def lien_impossible(src, dst):
        raise PermissionError("pas de lien dur")

    monkeypatch.setattr(vr.os, "link", lien_impossible)
    assert vr.retirer_abandonne(chemin) is False
    assert [f.name for f in tmp_path.iterdir()] == []
