import subprocess
import threading
from pathlib import Path

import marges
import numpy as np
import pytest

PAPIER = (239, 237, 232)
ENCRE = (11, 11, 15)


def image(fond=PAPIER):
    h, w = marges.H // marges.ECHELLE, marges.W // marges.ECHELLE
    return np.full((h, w, 3), fond, dtype=np.uint8)


def pave(img, x1, y1, x2, y2, couleur=ENCRE):
    """Pavé en coordonnées du reel (1080 x 1920)."""
    e = marges.ECHELLE
    img[y1 // e:y2 // e, x1 // e:x2 // e] = couleur
    return img


def test_fond_est_la_couleur_dominante():
    img = pave(image(), 100, 300, 500, 500)
    assert np.abs(marges.fond(img) - np.array(PAPIER)).max() <= 8


def test_contenu_dans_les_marges_ne_deborde_pas():
    img = pave(image(), 90, 270, 990, 900)
    assert marges.debordements(img, "A") == {}


def test_carte_a_x38_deborde_a_gauche():
    """Journal du marge gauche à x = 38 non signalée."""
    img = pave(image(), 38, 300, 500, 500)
    assert marges.debordements(img, "A") == {"gauche": 38}


def test_ecran_p7_deborde_des_deux_cotes_et_en_haut():
    """P7 v3, écran x 60-1020, y 245."""
    img = pave(image((23, 23, 23)), 60, 245, 1020, 1320, (255, 255, 255))
    out = marges.debordements(img, "plein")
    assert out["gauche"] == 60 and out["haut"] == 244 and abs(out["droite"] - 1020) <= marges.ECHELLE


def test_droite_de_la_moitie_basse_seulement_en_plein():
    img = pave(image(), 500, 1200, 980, 1300)
    assert marges.debordements(img, "plein") == {"droite basse": 978}
    assert marges.debordements(pave(image(), 500, 400, 980, 600), "plein") == {}


def test_bas_de_la_zone_compte_seulement_en_plein():
    img = pave(image(), 300, 1500, 700, 1600)
    assert marges.debordements(img, "plein") == {"bas": 1598}
    assert marges.debordements(img, "A") == {}


def test_trait_isole_de_quelques_pixels_ignore():
    img = image()
    img[300:302, 10:20] = ENCRE  # bruit de compression, pas du contenu
    assert marges.debordements(img, "A") == {}


def test_carte_sombre_sur_fond_sombre_detectee():
    """C5, le bord d'une carte #2F2F2F dépassait à x 1060 sans être vu."""
    img = pave(image((23, 23, 23)), 1060, 300, 1080, 800, (64, 64, 64))
    assert marges.debordements(img, "A") == {"droite": 1078}


def test_ecart_faible_du_decor_ignore():
    img = pave(image((23, 23, 23)), 0, 0, 1080, 960, (46, 46, 46))
    assert marges.debordements(img, "A") == {} or np.abs(marges.fond(img) - 46).max() <= 8


def test_sol_qui_traverse_le_cadre_est_du_decor():
    """Sol, rail, mur hachuré : ils touchent les deux bords, le décor peut passer dans la marge (zones masquées)."""
    img = pave(image(), 0, 880, 1080, 900)
    assert marges.debordements(img, "A") == {}


def test_trait_de_sol_arrete_avant_le_bord_est_du_decor():
    img = pave(image(), 40, 880, 1040, 886)
    assert marges.debordements(img, "A") == {}


def test_panneau_tres_large_reste_un_debordement():
    img = pave(image(), 40, 300, 1040, 500)
    assert marges.debordements(img, "A") == {"gauche": 40, "droite": 1038}


def test_objet_qui_touche_un_seul_bord_reste_un_debordement():
    img = pave(image(), 0, 300, 400, 500)
    assert marges.debordements(img, "A") == {"gauche": 0}


def test_sol_ne_cache_pas_un_personnage_hors_marge():
    img = pave(pave(image(), 0, 880, 1080, 900), 28, 500, 200, 800)
    assert marges.debordements(img, "A") == {"gauche": 28}


def test_mode_panneaux_ignore_le_decor_et_garde_le_panneau_blanc():
    """Capture n8n en décor : ses nœuds débordent, une fiche blanche, non."""
    img = pave(image((23, 23, 23)), 0, 400, 300, 440, (60, 180, 110))
    assert marges.debordements(img, "A", panneaux=True) == {}
    img = pave(img, 60, 500, 600, 800, (255, 255, 255))
    assert marges.debordements(img, "A", panneaux=True) == {"gauche": 60}


def test_tenus_garde_seulement_un_debordement_qui_dure():
    """Un objet qui sort du cadre traverse la marge : seul un débordement tenu compte."""
    mesures = [{"gauche": 40}, {"gauche": 30}, {}, {"gauche": 50}, {"gauche": 44}, {"gauche": 38}, {}]
    temps = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]
    assert marges.tenus(mesures, temps) == {"gauche": (38, 2.0)}


def test_tenus_prend_le_pire_cote_droit():
    mesures = [{"droite": 1000}, {"droite": 1050}, {"droite": 1010}]
    assert marges.tenus(mesures, [0.0, 0.2, 0.4]) == {"droite": (1050, 0.2)}


def test_instants_saute_entree_et_plans_sans_scene():
    plans = [
        {"de": 0.0, "a": 1.5, "mode": "A"},
        {"de": 1.5, "a": 2.5, "mode": "visage"},
        {"de": 2.5, "a": 3.5, "mode": "plein", "scene": "s/a.mp4", "entree": "glisse"},
    ]
    assert marges.plans_a_mesurer(plans, []) == [(2, 2.5 + 0.4 + 2 * marges.PAS, 3.5)]


def test_instants_saute_les_plans_ignores():
    plans = [{"de": 2.0, "a": 4.0, "mode": "A", "scene": "s/a.mp4"}]
    assert marges.plans_a_mesurer(plans, [[1.9, 4.1, "capture n8n en décor"]]) == []
    assert marges.plans_a_mesurer(plans, [[2.5, 3.0, "décor"]]) == [(0, 2.0 + 2 * marges.PAS, 4.0)]


def test_le_carton_de_fin_n_est_pas_mesure():
    """Le dernier plan se prolonge sous le carton, plein cadre par nature."""
    plans = [{"de": 40.0, "a": 44.0, "mode": "A", "scene": "s/a.mp4"}]
    assert marges.plans_a_mesurer(plans, [], 42.0) == [(0, 40.0 + 2 * marges.PAS, 42.0)]
    assert marges.plans_a_mesurer(plans, [], 40.1) == []


def test_plan_en_mode_panneaux_reste_mesure():
    plans = [{"de": 2.0, "a": 4.0, "mode": "A", "scene": "s/a.mp4"}]
    assert marges.plans_a_mesurer(plans, [[1.9, 4.1, "capture n8n", "panneaux"]]) == [(0, 2.0 + 2 * marges.PAS, 4.0)]
    assert marges.panneaux_a(3.0, [[1.9, 4.1, "capture n8n", "panneaux"]]) is True
    assert marges.panneaux_a(5.0, [[1.9, 4.1, "capture n8n", "panneaux"]]) is False


def test_ignore_sans_raison_refuse():
    with pytest.raises(ValueError):
        marges.plans_a_mesurer([], [[1.0, 2.0]])


def test_ignore_a_bornes_non_numeriques_refuse():
    with pytest.raises(ValueError):
        marges.plans_a_mesurer([], [["1", 2.0, "décor"]])


def test_filet_de_6_px_qui_depasse_detecte():
    img = pave(image(), 40, 400, 700, 406)
    assert marges.debordements(img, "A") == {"gauche": 40}


def test_controle_marges_lit_les_debordements_sur_une_vraie_video(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=0xEFEDE8:s=1080x1920:r=30:d=2",
         "-vf", "drawbox=x=30:y=400:w=300:h=300:color=black:t=fill", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    plans = [{"de": 0.0, "a": 2.0, "mode": "A", "scene": "s/a.mp4"}]
    out = marges.controle_marges(video, plans, [])
    assert len(out) == 1 and "gauche" in out[0]


def _petite_video(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=1080x1920:r=30:d=2",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    return video


def test_images_est_un_flux_une_image_a_la_fois(tmp_path):
    flux = marges._images(_petite_video(tmp_path), 0.0, 2.0)
    assert iter(flux) is flux  # générateur : pas de liste de toutes les images en mémoire
    img, t = next(flux)
    assert img.shape == (marges.H // marges.ECHELLE, marges.W // marges.ECHELLE, 3) and t == 0.0
    assert len(list(flux)) == 2 * marges.IMAGES_PAR_S - 1


def test_images_leve_si_ffmpeg_echoue(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        list(marges._images(tmp_path / "absente.mp4", 0.0, 1.0))


class _FfmpegBloque:
    """ffmpeg qui ne rend rien : read() attend le kill, comme un processus bloqué."""

    def __init__(self, cmd, **kw):
        self.stdout, self.returncode, self._libre = self, -9, threading.Event()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n):
        self._libre.wait(10)
        return b""

    def kill(self):
        self._libre.set()

    def wait(self):
        return self.returncode


def test_images_leve_apres_le_delai(monkeypatch):
    monkeypatch.setattr(marges, "DELAI_ANALYSE", 0.05)
    monkeypatch.setattr(marges.subprocess, "Popen", _FfmpegBloque)
    with pytest.raises(subprocess.TimeoutExpired):
        list(marges._images(Path("v.mp4"), 0.0, 2.0))
