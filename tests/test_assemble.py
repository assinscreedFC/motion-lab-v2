import json
import re
import shutil
import subprocess
from pathlib import Path

import assemble
import pytest
import verrou_rendu

WORDS = [{"text": " Le", "startMs": 100, "endMs": 400}, {"text": " lait.", "startMs": 400, "endMs": 900}]


def montage(**over):
    m = {
        "ouverture": {"mots": ["Lait"], "sortie": 0.9},
        "plans": [
            {"de": 0, "a": 0.9, "mode": "A", "scene": "scenes/s01-wide.mp4"},
            {"de": 0.9, "a": 2.0, "mode": "visage"},
        ],
    }
    m.update(over)
    return m


# --- validation de la fiche ------------------------------------------------

def test_validate_accepts_good_montage():
    assert assemble.validate(montage(), fin_voix=1.2) == []


def test_validate_reports_each_problem():
    bad = montage(plans=[
        {"de": 0, "a": 0.9, "mode": "B2"},
        {"de": 1.0, "a": 0.95, "mode": "plein"},
    ])
    del bad["ouverture"]
    errors = assemble.validate(bad, fin_voix=1.2)
    text = "\n".join(errors)
    assert "ouverture" in text
    assert "mode" in text
    assert "trou" in text
    assert "fin avant le début" in text
    assert "plein sans scène" in text
    assert "s'arrêtent à" in text


def test_validate_rejects_scene_path_outside_reel():
    bad = montage(plans=[{"de": 0, "a": 2.0, "mode": "A", "scene": "../../secret.mp4"}])
    assert any("chemin" in e for e in assemble.validate(bad, fin_voix=1.0))


def test_validate_requires_ouverture_words():
    assert any("1 à 3 mots" in e for e in assemble.validate(montage(ouverture={"mots": [], "sortie": 0.9}), 1.0))


@pytest.mark.parametrize("ouverture, attendu", [
    ({"mots": ["GEMINI"], "sortie": 1.5, "phrase": "Comment lire 40 pages en une soirée"}, None),
    ({"mots": ["GEMINI"], "sortie": 1.5, "phrase": "Trop court"}, "« phrase » de"),
    (
        {"mots": ["GEMINI"], "sortie": 1.5, "phrase": "un deux trois quatre cinq six sept huit neuf dix"},
        "« phrase » de",
    ),
    ({"mots": ["GEMINI"], "sortie": 1.5, "phrase": 42}, "« phrase » de"),
    ({"mots": ["GEMINI"], "sortie": 0.9, "phrase": "Comment lire 40 pages en une soirée"}, "pas le temps"),
])
def test_validate_ouverture_phrase(ouverture, attendu):
    erreurs = [e for e in assemble.validate(montage(ouverture=ouverture), 1.0) if e.startswith("ouverture")]
    assert (erreurs == []) if attendu is None else any(attendu in e for e in erreurs)


@pytest.mark.parametrize("ouverture, attendu", [
    ({"mode": "b", "sortie": 0.9}, None),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 500], "retour": 0.8}, None),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 500], "zoom": 2.0, "retour": 0.8}, None),
    ({"mode": "c", "sortie": 0.9}, "« detail »"),
    ({"mode": "c", "sortie": 0.9, "detail": [300]}, "« detail »"),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 500], "zoom": 5}, "« zoom »"),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 500], "retour": 0}, "« retour »"),
    ({"mode": "d", "sortie": 0.9}, "« mode »"),
    ({"mode": "b", "sortie": 0.9, "phrase": "Comment lire 40 pages en une soirée"}, "sans aplat"),
    ({"mode": "b"}, "« sortie »"),
])
def test_validate_ouverture_mode(ouverture, attendu):
    """Ouverture B/C : l'outil dès 0 s, sans aplat de couleur ni rubans."""
    erreurs = [e for e in assemble.validate(montage(ouverture=ouverture), 1.0) if e.startswith("ouverture")]
    assert (erreurs == []) if attendu is None else any(attendu in e for e in erreurs)


@pytest.mark.parametrize("plan1", [{"de": 0, "a": 0.9, "mode": "A"}, {"de": 0, "a": 0.9, "mode": "visage"}])
def test_validate_ouverture_mode_exige_l_outil_a_zero(plan1):
    plans = [plan1, {"de": 0.9, "a": 2.0, "mode": "visage"}]

    erreurs = assemble.validate(montage(ouverture={"mode": "b", "sortie": 0.9}, plans=plans), 1.2)

    assert any("1er plan sans scène" in e for e in erreurs)


@pytest.mark.parametrize("ouverture, attendu", [
    ({"mode": "b", "sortie": 1.5}, "au-delà du 1er plan"),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 500], "retour": 1.2}, "au-delà du 1er plan"),
    ({"mode": "c", "sortie": 0.9, "detail": [300, 1200], "retour": 0.8}, "hors de la scène"),
])
def test_validate_ouverture_mode_reste_dans_le_premier_plan(ouverture, attendu):
    erreurs = [e for e in assemble.validate(montage(ouverture=ouverture), 1.0) if e.startswith("ouverture")]

    assert any(attendu in e for e in erreurs)


def test_validate_ouverture_c_detail_en_plein_ecran_jusqu_a_1920():
    plans = [{"de": 0, "a": 2.0, "mode": "plein", "scene": "scenes/s01-tall.mp4"}]
    ouverture = {"mode": "c", "sortie": 0.9, "detail": [300, 1500], "retour": 1.5}

    assert assemble.validate(montage(ouverture=ouverture, plans=plans), 2.0) == []


def test_retour_c_par_defaut_est_celui_du_rendu():
    """Même valeur que RETOUR_C de Reel.tsx : sans « retour », la poussée dure 1,5 s, plus que ce 1er plan."""
    plans = [{"de": 0, "a": 1.2, "mode": "A", "scene": "scenes/s01-wide.mp4"}, {"de": 1.2, "a": 2.0, "mode": "visage"}]
    ouverture = {"mode": "c", "sortie": 0.9, "detail": [300, 500]}

    erreurs = assemble.validate(montage(ouverture=ouverture, plans=plans), 2.0)

    assert any("au-delà du 1er plan" in e for e in erreurs)


def test_sound_doubles_en_mode_b_c_seul_le_choc_de_0_s_est_deja_joue():
    m = montage(ouverture={"mode": "c", "sortie": 0.9, "detail": [300, 500]}, sons=[[0.9, "transition"]])

    assert not any("l'ouverture" in e for e in assemble.validate(m, 1.2))


# --- props -----------------------------------------------------------------

def test_default_fin_voix_after_last_word():
    assert assemble.default_fin_voix(WORDS) == pytest.approx(0.9 + assemble.FIN_MARGE)


def test_build_props_fills_paths_frames_and_words(tmp_path):
    m = montage()
    props = assemble.build_props(m, "2026-10-20-lait", WORDS, face_frames=120, scene_frames={"scenes/s01-wide.mp4": 40})
    assert props["face"] == "reels/2026-10-20-lait/face.mp4"
    assert props["faceFrames"] == 120
    assert props["mots"] == WORDS
    assert props["finVoix"] == pytest.approx(assemble.default_fin_voix(WORDS))
    assert props["plans"][0]["scene"] == "reels/2026-10-20-lait/scenes/s01-wide.mp4"
    assert props["plans"][0]["frames"] == 40
    assert "scene" not in props["plans"][1]
    assert m["plans"][0]["scene"] == "scenes/s01-wide.mp4"  # la fiche d'origine n'est pas modifiée


def test_build_props_overrides_example_defaults():
    """Remotion fusionne les props avec defaultProps (le reel lait) : chaque champ optionnel doit être écrit."""
    props = assemble.build_props(montage(), "x", WORDS, 10, {"scenes/s01-wide.mp4": 1})
    assert props["voix"] == "reels/x/" + assemble.VOIX_FICHIER   # la voix traitée, pas le son brut du visage
    assert props["bandeaux"] == [] and props["volets"] == [] and props["sons"] == []
    assert props["premiereImage"] == 0
    assert props["fin"] == {}


def test_build_props_keeps_explicit_optional_fields():
    m = montage(voix="reels/x/voix.wav", bandeaux=[{"texte": "A", "de": 0, "a": 1}], premiereImage=8)
    props = assemble.build_props(m, "x", WORDS, 10, {"scenes/s01-wide.mp4": 1})
    assert props["voix"] == "reels/x/voix.wav" and props["premiereImage"] == 8 and len(props["bandeaux"]) == 1


def test_build_props_keeps_explicit_fin_voix():
    props = assemble.build_props(montage(finVoix=1.5), "x", WORDS, 10, {"scenes/s01-wide.mp4": 1})
    assert props["finVoix"] == 1.5



def test_build_props_extends_last_plan_under_end_card():
    """Le carton naît sur le dernier plan : un plan qui s'arrête avant la fin du carton laisse du noir (M7)."""
    props = assemble.build_props(montage(finVoix=1.5), "x", WORDS, 10, {"scenes/s01-wide.mp4": 1})
    assert props["plans"][-1]["a"] == pytest.approx(1.5 + assemble.CARTON)


def test_build_props_keeps_last_plan_longer_than_end_card():
    m = montage(finVoix=1.0)
    m["plans"][-1]["a"] = 9.0
    props = assemble.build_props(m, "x", WORDS, 10, {"scenes/s01-wide.mp4": 1})
    assert props["plans"][-1]["a"] == 9.0


def test_held_plans_flags_scene_shorter_than_plan():
    """Une scène plus courte que son plan fige sur sa dernière image avant la coupe."""
    plans = [{"de": 0.0, "a": 2.0, "scene": "s.mp4", "t0": 0.0, "frames": 40}, {"de": 2.0, "a": 4.0}]
    warnings = assemble.held_plans(plans, fin_voix=10.0)
    assert len(warnings) == 1 and "21 images" in warnings[0]


def test_held_plans_accepts_scene_covering_its_plan():
    plans = [{"de": 1.0, "a": 2.0, "scene": "s.mp4", "t0": 0.0, "frames": 61}, {"de": 2.0, "a": 4.0}]
    assert assemble.held_plans(plans, fin_voix=10.0) == []


def test_held_plans_judges_last_plan_until_end_card():
    plans = [{"de": 0.0, "a": 5.0, "scene": "s.mp4", "t0": 0.0, "frames": 91}]
    assert assemble.held_plans(plans, fin_voix=3.0) == []


def test_sound_doubles_flags_end_card_and_opening_sounds():
    """N3 le fin et fin-carillon doublés au carton ; un son déjà joué par l'ouverture."""
    assert len(assemble.sound_doubles([[7.0, "fin"], [1.5, "tick"]], sortie=0.9)) == 1
    doubles = assemble.sound_doubles(
        [[0, "ouverture"], [0.9, "transition"], [1.8, "tick"], [2.5, "transition"]], sortie=0.9
    )
    assert len(doubles) == 2 and all("l'ouverture" in d for d in doubles)


def test_sound_density_accepts_three_sounds_in_eighteen_seconds():
    """au plus ≈ 1 son / 6 s (8 sons par 18 s étaient trop denses)."""
    sons = [[1.0 + i * 6.0, nom] for i, nom in enumerate(["connus/pop-1", "connus/whoosh-1", "connus/clic-1"])]
    assert assemble.sound_density_errors(sons, fin_voix=18.0) == []


def test_sound_density_refuses_fourth_sound_in_a_window():
    sons = [[1.0 + i * 3.0, f"connus/pop-{i}"] for i in range(4)]
    errors = assemble.sound_density_errors(sons, fin_voix=18.0)
    assert errors and "plafond 3" in errors[0]


def test_sound_density_prorates_short_reel():
    """Sur 6 s, le plafond est floor(6 x 3 / 18) = 1 son."""
    assert assemble.sound_density_errors([[1.0, "connus/pop-1"]], fin_voix=6.0) == []
    errors = assemble.sound_density_errors([[1.0, "connus/pop-1"], [4.0, "connus/clic-1"]], fin_voix=6.0)
    assert errors and "plafond 1" in errors[0]


def test_sound_density_refuses_same_file_more_than_three_times():
    sons = [[2.0 + i * 10.0, "connus/pop-1"] for i in range(4)]
    errors = assemble.sound_density_errors(sons, fin_voix=40.0)
    assert any("« connus/pop-1 » joué 4 fois" in e for e in errors)


def test_validate_refuses_dense_sounds_and_sounds_outside_the_pool():
    banque = {"connus/pop-1": {}}
    m = montage(sons=[[1.0 + i * 1.2, "connus/pop-1"] for i in range(3)] + [[12.0, "tick"]])
    m["plans"] = [{"de": 0, "a": 2.0, "mode": "visage"}]
    text = "\n".join(assemble.validate(m, fin_voix=14.0, banque=banque))
    assert "plafond" in text and "« tick » hors des sons connus" in text


def test_validate_accepts_only_pool_ids_from_the_index():
    """un id de banque hors de assets/sfx/connus (bruitage obscur) est refusé."""
    banque = {"connus/whoosh-1": {}, "kenney-impact/impactWood_heavy_002": {}}
    assert assemble.validate(montage(sons=[[1.0, "connus/whoosh-1"]]), fin_voix=2.0, banque=banque) == []
    errors = assemble.validate(montage(sons=[[1.0, "kenney-impact/impactWood_heavy_002"]]), fin_voix=2.0,
                               banque=banque)
    assert any("hors des sons connus" in e for e in errors)


def test_build_props_applies_preroll_and_splits_bank_sounds():
    m = montage(sons=[[1.0, "tick"], [0.0, "transition"], [2.0, "kenney-impact/impactWood_heavy_002"]])
    props = assemble.build_props(m, "x", WORDS, 10, {"scenes/s01-wide.mp4": 1},
                                 attaques={"tick": 0.05, "transition": 0.03,
                                           "kenney-impact/impactWood_heavy_002": 0.01})
    assert props["sons"] == [[0.95, "tick"], [0.0, "transition"]]
    assert props["sonsBanque"] == [{"at": 1.99, "src": "da/sfx-banque/kenney-impact/impactWood_heavy_002.mp3"}]
    assert m["sons"][0] == [1.0, "tick"]  # la fiche n'est pas modifiée


@pytest.mark.skipif(not (assemble.STUDIO / "src").is_dir(), reason="projet Remotion absent (MOTION_LAB_STUDIO)")
def test_kit_names_match_the_typescript_sources():
    """Les noms du kit D et de sfx-plus sont écrits deux fois (Python et TSX) : ce test garde l'accord."""
    studio = assemble.STUDIO / "src" / "da"
    kit = re.findall(r'^  ([\w"-]+): [\d.]+,', (studio / "sfx.tsx").read_text(encoding="utf-8"), re.M)
    plus_src = (studio / "ReelLaitB1Etiquette.tsx").read_text(encoding="utf-8")
    plus = re.findall(r'^  "?([\w-]+)"?: [\d.]+,', plus_src[plus_src.index("GAINS_PLUS"):], re.M)
    assert set(k.strip('"') for k in kit) == set(assemble.SONS_KIT_D)
    assert set(p.strip('"') for p in plus) == set(assemble.SONS_PLUS)


def test_banque_gain_brings_sound_to_target_loudness_without_clipping():
    assert assemble.gain_banque(lufs_m=-30.0, pic_db=-10.0) == pytest.approx(
        min(assemble.BANQUE_LUFS_M_CIBLE + 30.0, assemble.BANQUE_PIC_MAX + 10.0))
    assert assemble.gain_banque(lufs_m=-30.0, pic_db=-1.0) == pytest.approx(assemble.BANQUE_PIC_MAX + 1.0)


def _sinus(path: Path, duree: float, volume: float) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=800:duration={duree}",
                    "-af", f"volume={volume}", "-ac", "2", str(path)], check=True)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_lufs_momentane_max_suit_le_volume(tmp_path):
    _sinus(tmp_path / "a.wav", 1.0, 0.1)
    _sinus(tmp_path / "b.wav", 1.0, 0.2)
    ecart = assemble.lufs_momentane_max(tmp_path / "b.wav") - assemble.lufs_momentane_max(tmp_path / "a.wav")
    assert ecart == pytest.approx(6.0, abs=0.3)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_copy_banque_met_un_clic_et_un_son_long_au_meme_volume_percu(tmp_path, monkeypatch):
    """normalisés au RMS, un whoosh passait au-dessus de la voix et un clic devenait inaudible
    (18 dB d'écart)."""
    import sfx_index

    source = tmp_path / "banque"
    (source / "pack").mkdir(parents=True)
    _sinus(source / "pack" / "clic.wav", 0.08, 0.05)
    _sinus(source / "pack" / "long.wav", 1.5, 0.02)
    monkeypatch.setattr(sfx_index, "SFX_DIR", source)
    entries, _ = sfx_index.build_index(source)
    dossier = tmp_path / "public"
    assemble.copy_banque(["pack/clic", "pack/long"], {e["id"]: e for e in entries}, dossier)
    clic = assemble.lufs_momentane_max(dossier / "pack" / "clic.mp3")
    long_ = assemble.lufs_momentane_max(dossier / "pack" / "long.mp3")
    assert clic == pytest.approx(assemble.BANQUE_LUFS_M_CIBLE, abs=1.0)
    assert long_ == pytest.approx(assemble.BANQUE_LUFS_M_CIBLE, abs=1.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_copy_banque_writes_short_normalized_mp3(tmp_path, monkeypatch):
    """La copie de banque est un mp3 de BANQUE_DUREE_MAX au plus, sous le niveau moyen et la crête visés."""
    import sfx_index

    source = tmp_path / "banque"
    (source / "pack").mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=4",
                    "-af", "adelay=100|100,volume=0.2", "-ac", "2", str(source / "pack" / "clac.wav")], check=True)
    monkeypatch.setattr(sfx_index, "SFX_DIR", source)
    entries, _ = sfx_index.build_index(source)
    dossier = tmp_path / "public"
    assemble.copy_banque(["pack/clac"], {e["id"]: e for e in entries}, dossier)
    mesure = sfx_index.mesure(dossier / "pack" / "clac.mp3")
    assert mesure["duree"] <= assemble.BANQUE_DUREE_MAX + 0.05
    assert assemble.lufs_momentane_max(dossier / "pack" / "clac.mp3") <= assemble.BANQUE_LUFS_M_CIBLE + 0.5
    assert mesure["pic_dbfs"] <= assemble.BANQUE_PIC_MAX + 0.5
    assert mesure["attaque"] == pytest.approx(0.1, abs=0.03)


# --- mastering et contrôles ------------------------------------------------

def test_parse_loudnorm_reads_last_json_block():
    stderr = 'bla\n[Parsed_loudnorm_0 @ 0x1]\n{\n "input_i" : "-20.5",\n "input_tp" : "-3.0",\n' \
             ' "input_lra" : "4.1",\n "input_thresh" : "-31.0",\n "target_offset" : "0.2"\n}\n'
    m = assemble.parse_loudnorm(stderr)
    assert m["input_i"] == "-20.5" and m["target_offset"] == "0.2"


def test_parse_loudnorm_without_json_fails():
    with pytest.raises(ValueError):
        assemble.parse_loudnorm("rien")


def test_gain_master_reaches_target_when_peaks_allow():
    assert assemble.gain_master(-20.0, -12.0) == pytest.approx(assemble.LUFS + 20.0)


def test_gain_master_caps_the_limiting_on_peaks():
    # crête -0,2 : au plus LIMITE_MAX_DB de crête écrasée sous le plafond du limiteur
    gain = assemble.gain_master(-24.0, -0.2)
    assert gain == pytest.approx(assemble.LIMITE_MAX_DB + assemble.PLAFOND_DBFS + 0.2)
    assert gain < assemble.LUFS + 24.0


def test_master_vise_le_niveau_des_reels_de_la_plateforme():
    # à -13,4 LUFS, le reel paraît bien plus bas que les autres en défilant
    assert assemble.LUFS == -10


def test_chaine_master_gain_puis_limiteur_sans_compresseur():
    # la voix est compressée seule avant le mix ; recompresser le mix écrasait aussi les sons
    chaine = assemble.chaine_master(6.0)
    assert chaine.index("volume=6.00dB") < chaine.index("alimiter")
    assert "acompressor" not in chaine


def test_traitement_voix_allege_les_graves_compresse_puis_donne_de_la_presence():
    # Choisi à l'aveugle au niveau réel du master : coupe-bas 100 Hz
    v = assemble.VOIX_TRAITEMENT
    assert v.startswith("highpass=f=100:poles=2,equalizer=f=250:t=q:w=1.5:g=-4,")
    assert v.index("acompressor") < v.index("equalizer=f=1500") < v.index("equalizer=f=3500")


def test_traitement_voix_sans_aigus_pousses_ni_effets_qui_denaturent():
    # Exciter, speechnorm, de-esser et aigus poussés
    # (+8 dB vers 7-8 kHz) retirés ; la voix brute sonnait mieux, il ne lui manquait que du volume
    v = assemble.VOIX_TRAITEMENT
    for retire in ("aexciter", "speechnorm", "deesser", "adynamicequalizer", "f=7000", "f=8000", "highshelf"):
        assert retire not in v


def test_validate_gestes_accepte_transition_et_gestes_connus():
    p = {"entree": "recul", "gestes": [{"type": "sec", "de": 6.5}, {"type": "lent", "de": 38.2, "a": 39.5}]}
    assert assemble._validate_gestes(p, 3) == []


def test_validate_gestes_refuse_une_transition_inconnue():
    assert "transition inconnue « fondu »" in assemble._validate_gestes({"entree": "fondu"}, 3)[0]


@pytest.mark.parametrize("geste", [{"type": "tremble", "de": 1}, {"type": "sec"}, "sec"])
def test_validate_gestes_refuse_un_geste_mal_forme(geste):
    assert "geste mal formé" in assemble._validate_gestes({"gestes": [geste]}, 3)[0]


def test_validate_gestes_refuse_le_format_a():
    assert "sans effet" in assemble._validate_gestes({"mode": "A", "gestes": [{"type": "sec", "de": 1}]}, 3)[0]


def test_validate_durees_refuse_un_plan_trop_court_pour_ses_transitions():
    plans = [{"de": 0, "a": 1}, {"de": 1, "a": 1.5, "entree": "montee"}, {"de": 1.5, "a": 5, "entree": "centre"}]
    assert "plan 2" in assemble._validate_durees_transitions(plans)[0]


def test_validate_durees_accepte_un_plan_assez_long():
    plans = [{"de": 0, "a": 1}, {"de": 1, "a": 2.1, "entree": "montee"}, {"de": 2.1, "a": 5, "entree": "centre"}]
    assert assemble._validate_durees_transitions(plans) == []


@pytest.mark.skipif(not (assemble.STUDIO / "src").is_dir(), reason="projet Remotion absent (MOTION_LAB_STUDIO)")
def test_transitions_et_gestes_restent_identiques_en_python_et_en_typescript():
    ts = (Path(assemble.__file__).parents[1] / "studio/src/reel/transitions.ts").read_text(encoding="utf8")
    durees = re.search(r"DUREE_ENTREE: Record<Entree, number> = \{(.*?)\}", ts, re.S).group(1)
    assert {k: float(v) for k, v in re.findall(r"(\w+): ([\d.]+)", durees)} == assemble.ENTREES
    assert set(re.findall(r'"(\w+)"', re.search(r"type TypeGeste = ([^;]+);", ts).group(1))) == assemble.GESTES


def test_debruitage_plein_par_defaut():
    # plein gardé (ventilo audible dans les blancs sans débruitage)
    assert assemble.DEBRUITAGE == ["-D", "--pf"]


def test_debruitage_refuse_un_binaire_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "DEEP_FILTER", tmp_path / "absent.exe")
    with pytest.raises(FileNotFoundError, match="DeepFilterNet"):
        assemble.debruiter(tmp_path / "in.wav", tmp_path)


def _faux_binaire(tmp_path, monkeypatch, run):
    binaire = tmp_path / "deep-filter.exe"
    binaire.write_bytes(b"")
    monkeypatch.setattr(assemble, "DEEP_FILTER", binaire)
    monkeypatch.setattr(assemble.subprocess, "run", run)


def test_debruitage_remonte_le_message_d_erreur_du_binaire(tmp_path, monkeypatch):
    def run(cmd, **kw):
        raise subprocess.CalledProcessError(1, cmd, output=b"", stderr=b"modele introuvable")
    _faux_binaire(tmp_path, monkeypatch, run)
    with pytest.raises(RuntimeError, match="modele introuvable"):
        assemble.debruiter(tmp_path / "in.wav", tmp_path / "dfn")


def test_debruitage_passe_les_options_reglees(tmp_path, monkeypatch):
    appels = []
    monkeypatch.setattr(assemble, "DEBRUITAGE", ["-D", "--pf", "-a", "12"])
    _faux_binaire(tmp_path, monkeypatch, lambda cmd, **kw: appels.append(cmd))
    with pytest.raises(RuntimeError, match="aucun fichier"):
        assemble.debruiter(tmp_path / "in.wav", tmp_path / "dfn")
    assert appels[0][1:] == ["-D", "--pf", "-a", "12", "-o", str(tmp_path / "dfn"), str(tmp_path / "in.wav")]


def test_debruitage_renvoie_le_wav_ecrit_par_le_binaire(tmp_path, monkeypatch):
    def run(cmd, **kw):
        sortie = Path(cmd[-2]) / Path(cmd[-1]).name
        sortie.parent.mkdir(parents=True)
        sortie.write_bytes(b"RIFF")
    _faux_binaire(tmp_path, monkeypatch, run)
    assert assemble.debruiter(tmp_path / "in.wav", tmp_path / "dfn") == tmp_path / "dfn" / "in.wav"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_traiter_voix_sans_debruitage_n_appelle_pas_deepfilternet(tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "DEBRUITAGE", None)
    monkeypatch.setattr(assemble, "DEEP_FILTER", tmp_path / "absent.exe")
    src = tmp_path / "face.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=1", "-c:a", "aac",
                    str(src)], check=True)
    assemble.traiter_voix(src, tmp_path / "voix.wav")
    assert (tmp_path / "voix.wav").exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_traiter_voix_cale_la_voix_a_voix_lufs_quel_que_soit_le_rush(tmp_path, monkeypatch):
    """un rush faible (-25 LUFS) laissait les crêtes des sons bloquer le gain du master."""
    monkeypatch.setattr(assemble, "DEBRUITAGE", None)
    for volume in (0.02, 0.2):
        src = tmp_path / f"face-{volume}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=1000:duration=3",
                        "-af", f"volume={volume}", "-c:a", "aac", str(src)], check=True)
        out = tmp_path / f"voix-{volume}.wav"
        assemble.traiter_voix(src, out)
        assert float(assemble.mesure_loudnorm(out)["input_i"]) == pytest.approx(assemble.VOIX_LUFS, abs=1.0)


def test_filtre_voix_corrige_le_dictaphone_seulement_si_demande():
    """Même -10 LUFS, mais la voix Dictaphone a
    +1,4 dB sous 250 Hz et -1,1 dB entre 250 Hz et 1 kHz ; le haut-parleur du téléphone perd ces graves."""
    assert assemble.filtre_voix(None) == assemble.VOIX_TRAITEMENT + "," + assemble.VOIX_CORRECTION_DJI
    dicta = assemble.filtre_voix("dictaphone")
    assert dicta.startswith(assemble.VOIX_TRAITEMENT + ",")
    assert dicta.endswith(assemble.VOIX_CORRECTION_DICTAPHONE)


def test_validate_refuse_un_micro_inconnu():
    m = {"ouverture": {"mots": ["A"], "sortie": 1.0}, "plans": [{"de": 0, "a": 2, "mode": "face"}],
         "micro": "iphone"}
    assert any("micro" in e for e in assemble.validate(m, 2.0))
    m["micro"] = "dictaphone"
    assert not any("micro" in e for e in assemble.validate(m, 2.0))


def test_chaine_voix_limite_les_cretes_au_plafond():
    chaine = assemble.chaine_voix(7.0)
    assert chaine.startswith("volume=7.00dB,alimiter=")
    assert f"limit={10 ** (assemble.VOIX_PLAFOND_DBFS / 20):.4f}" in chaine


@pytest.mark.skipif(shutil.which("ffmpeg") is None or not assemble.DEEP_FILTER.exists(),
                    reason="ffmpeg ou DeepFilterNet absent")
def test_traiter_voix_ecrit_un_wav_de_meme_duree(tmp_path):
    src = tmp_path / "face.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=2", "-c:a", "aac",
                    str(src)], check=True)
    out = tmp_path / "voix.wav"
    assemble.traiter_voix(src, out)
    duree = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                  str(out)], capture_output=True, text=True, check=True).stdout)
    assert duree == pytest.approx(2.0, abs=0.05)


def test_gain_max_ne_borne_que_l_ecrasement_des_cretes():
    # la passe de correction rattrape le volume perdu dans le limiteur : seul l'écrasement des crêtes la borne
    assert assemble.gain_max(-4.0) == pytest.approx(assemble.PLAFOND_DBFS + assemble.LIMITE_MAX_DB + 4.0)
    assert assemble.gain_max(-4.0) > assemble.gain_master(-22.0, -4.0)


def test_gain_master_lowers_a_loud_mix():
    assert assemble.gain_master(-8.0, -0.5) == pytest.approx(assemble.LUFS + 8.0)


def test_gain_sous_crete_baisse_le_gain_quand_l_aac_depasse():
    # Crête vraie +0,5 dBFS après l'AAC alors que le limiteur plafonne à -2
    gain = assemble.gain_sous_crete(13.4, 0.5)
    assert gain == pytest.approx(13.4 - (0.5 - assemble.CRETE_MAX_DBFS) - assemble.CRETE_MARGE_DB)


def test_gain_sous_crete_ne_touche_pas_une_crete_correcte():
    assert assemble.gain_sous_crete(13.0, -1.5) == 13.0


def test_check_times_one_per_plan_middle():
    plans = [{"de": 0, "a": 1.0}, {"de": 1.0, "a": 3.0}]
    assert assemble.check_times(plans, fin_voix=3.0) == [0.5, 2.0, 3.0 + assemble.CARTON / 2]


def test_zones_filter_tints_bottom_and_lower_right():
    f = assemble.zones_filter()
    assert f"y={assemble.ZONE_BAS_Y}" in f and f"x={assemble.ZONE_DROITE_X}" in f


# --- bout en bout (ffmpeg) -------------------------------------------------

@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_count_frames_and_master(tmp_path):
    src = tmp_path / "brut.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=108x192:rate=30:duration=2",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-shortest", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)],
        check=True,
    )
    assert assemble.count_frames(src) == 60
    out = tmp_path / "final.mp4"
    bilan = assemble.master(src, out)
    assert out.exists() and assemble.count_frames(out) == 60
    assert bilan["lufs"] == pytest.approx(assemble.LUFS, abs=1.0)
    assert bilan["crete_dbfs"] <= assemble.PLAFOND_DBFS + 0.6


def test_main_reports_invalid_montage(tmp_path, capsys):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "words.json").write_text(json.dumps(WORDS), encoding="utf-8")
    (tmp_path / "work" / "cut_eyes.mp4").write_bytes(b"")
    (tmp_path / "montage.json").write_text(json.dumps(montage(plans=[])), encoding="utf-8")
    assert assemble.main([str(tmp_path)]) == 1
    assert "aucun plan" in capsys.readouterr().err


def test_main_reports_missing_files(tmp_path, capsys):
    assert assemble.main([str(tmp_path)]) == 1
    assert "manquant" in capsys.readouterr().err


def test_validate_requires_numeric_sortie_and_scene_for_A_after_opening():
    m = montage(ouverture={"mots": ["Lait"]})
    m["plans"] = [{"de": 0, "a": 0.9, "mode": "A"}, {"de": 0.9, "a": 2.0, "mode": "A"}]
    text = "\n".join(assemble.validate(m, fin_voix=2.0))
    assert "sortie" in text
    assert "plan 2 : format A sans scène" in text
    ok = montage(plans=[{"de": 0, "a": 0.9, "mode": "A"}, {"de": 0.9, "a": 2.0, "mode": "visage"}])
    assert assemble.validate(ok, fin_voix=2.0) == []


def test_validate_rejects_malformed_entries():
    m = montage(bandeaux=[{"texte": "x"}], volets=["a"], sons=[[1.0]])
    m["plans"] = ["oops", {"de": "0", "a": 2.0, "mode": "visage"}]
    text = "\n".join(assemble.validate(m, fin_voix=1.0))
    assert "bandeau 1" in text and "volets" in text and "son 1" in text
    assert "plan 1" in text and "plan 2" in text


def test_parse_loudnorm_rejects_silent_audio():
    stderr = '{\n "input_i" : "-inf",\n "input_tp" : "-inf",\n "input_lra" : "0",\n' \
             ' "input_thresh" : "-inf",\n "target_offset" : "inf"\n}'
    with pytest.raises(ValueError, match="muet"):
        assemble.parse_loudnorm(stderr)


def test_check_times_never_past_the_end():
    times = assemble.check_times([{"de": 0, "a": 10.0}], fin_voix=2.0)
    assert times[0] == pytest.approx(2.0 + assemble.CARTON - assemble.CONTROL_MARGIN)


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe absent")
def test_count_frames_with_side_data(tmp_path):
    """ffprobe ajoute une virgule finale (« 30, ») quand le flux porte des données annexes (rendus Remotion)."""
    src = tmp_path / "src.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=108x192:rate=30:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    rotated = tmp_path / "rotated.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-display_rotation", "90", "-i", str(src), "-c", "copy", str(rotated)], check=True
    )
    assert assemble.count_frames(rotated) == 30


def _keyframes(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey", "-show_entries", "frame=pts_time",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return [float(x.strip(",")) for x in out.stdout.split()]


def test_seekable_copy_adds_keyframes_without_b_frames(tmp_path):
    """Scènes animate : une seule image clé et des images B → Remotion échoue (« No frame found »)."""
    src = tmp_path / "scene.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=108x96:rate=30:duration=3",
         "-c:v", "libx264", "-g", "9999", "-bf", "2", "-pix_fmt", "yuv420p", str(src)],
        check=True,
    )
    dst = tmp_path / "copie.mp4"
    assemble.seekable_copy(src, dst)
    assert assemble.count_frames(dst) == 90
    keys = _keyframes(dst)
    assert len(keys) >= 6 and max(b - a for a, b in zip(keys, keys[1:])) <= 0.51
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=has_b_frames",
         "-of", "csv=p=0", str(dst)],
        capture_output=True, text=True, check=True,
    )
    assert probe.stdout.strip().strip(",") == "0"


def _fake_remotion(monkeypatch, failures):
    """Remplace l'appel à Remotion : échoue `failures` fois puis réussit ; renvoie la liste des appels."""
    calls = []

    def run(cmd, cwd, delai):
        calls.append(cmd)
        if len(calls) <= failures:
            raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(verrou_rendu, "lancer_rendu", run)
    monkeypatch.setattr(assemble.shutil, "which", lambda name: "npx")
    return calls


def test_render_retries_once_after_random_failure(monkeypatch, tmp_path):
    """« No frame found » arrive au hasard même sans rendu concurrent : un 2e essai suffit."""
    calls = _fake_remotion(monkeypatch, failures=1)
    assemble.render(tmp_path / "props.json", tmp_path / "brut.mp4")
    assert len(calls) == 2


def test_render_limits_concurrency(monkeypatch, tmp_path):
    """Sans limite, un rendu a déjà été stoppé par manque de mémoire."""
    calls = _fake_remotion(monkeypatch, failures=0)
    assemble.render(tmp_path / "props.json", tmp_path / "brut.mp4")
    assert f"--concurrency={assemble.RENDER_CONCURRENCY}" in calls[0]


def test_render_raises_when_every_attempt_fails(monkeypatch, tmp_path):
    calls = _fake_remotion(monkeypatch, failures=assemble.RENDER_ATTEMPTS)
    with pytest.raises(subprocess.CalledProcessError):
        assemble.render(tmp_path / "props.json", tmp_path / "brut.mp4")
    assert len(calls) == assemble.RENDER_ATTEMPTS


def test_count_frames_without_video_stream(tmp_path):
    wav = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=0.2", str(wav)], check=True)
    with pytest.raises(ValueError, match="flux vidéo"):
        assemble.count_frames(wav)


def test_main_refuses_unsafe_reel_folder_name(tmp_path, capsys):
    folder = tmp_path / "mon reel"
    (folder / "work").mkdir(parents=True)
    (folder / "work" / "words.json").write_text(json.dumps(WORDS), encoding="utf-8")
    (folder / "work" / "cut_eyes.mp4").write_bytes(b"")
    m = montage(plans=[{"de": 0, "a": 2.0, "mode": "visage"}])
    (folder / "montage.json").write_text(json.dumps(m), encoding="utf-8")
    assert assemble.main([str(folder)]) == 1
    assert "refusé" in capsys.readouterr().err


def test_main_reports_missing_scene_before_touching_public(tmp_path, capsys):
    folder = tmp_path / "2026-10-20-test"
    (folder / "work").mkdir(parents=True)
    (folder / "work" / "words.json").write_text(json.dumps(WORDS), encoding="utf-8")
    (folder / "work" / "cut_eyes.mp4").write_bytes(b"")
    (folder / "montage.json").write_text(json.dumps(montage()), encoding="utf-8")
    assert assemble.main([str(folder)]) == 1
    assert "scènes manquantes" in capsys.readouterr().err
    assert not (assemble.PUBLIC_REELS / folder.name).exists()


def test_main_assembles_each_reel_in_turn_then_checks_it(monkeypatch, tmp_path, capsys):
    """Plusieurs reels en une commande : rendus à la file (pas de boucles d'attente), contrôle après chacun."""
    import controle

    done, checked = [], []
    monkeypatch.setattr(
        assemble, "assemble_one", lambda folder: done.append(folder.name) or (1 if folder.name == "b" else 0)
    )
    monkeypatch.setattr(controle, "main", lambda argv: checked.append(argv[0]) or 0)
    assert assemble.main([str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c")]) == 1
    assert done == ["a", "b", "c"]
    assert [p.split("\\")[-1].split("/")[-1] for p in checked] == ["a", "c"]
    assert "== b" in capsys.readouterr().out


def test_validate_signale_chaque_son_mal_forme():
    m = montage(sons=[[1.0, "tick"], [2.0], ["x", "tick"]])
    text = "\n".join(assemble.validate(m, fin_voix=1.0))
    assert "son 2 mal formé" in text and "son 3 mal formé" in text


def test_load_banque_index_illisible_donne_erreur_claire(tmp_path, monkeypatch):
    import sfx_index

    index = tmp_path / "index.json"
    index.write_text("{pas du json", encoding="utf-8")
    monkeypatch.setattr(sfx_index, "INDEX_PATH", index)
    with pytest.raises(ValueError, match="index.json"):
        assemble.load_banque()


def test_copy_banque_refuse_chemin_hors_banque_ou_destination_hors_dossier(tmp_path):
    entree = {"chemin": "../../secret.wav", "rms_dbfs": -30.0, "pic_dbfs": -10.0}
    with pytest.raises(ValueError, match="hors"):
        assemble.copy_banque(["pack/clac"], {"pack/clac": entree}, tmp_path / "public")
    entree = {"chemin": "pack/clac.wav", "rms_dbfs": -30.0, "pic_dbfs": -10.0}
    with pytest.raises(ValueError, match="hors"):
        assemble.copy_banque(["../evade"], {"../evade": entree}, tmp_path / "public")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_copy_banque_mesure_la_partie_copiee(tmp_path, monkeypatch):
    """Son long : doux les 2,5 premières secondes (la copie), fort ensuite.
    Le gain vient de la copie, pas du fichier."""
    import sfx_index

    source = tmp_path / "banque"
    (source / "pack").mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=2.5",
                    "-af", "volume=0.05", "-ac", "2", str(source / "pack" / "doux.wav")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=frequency=300:duration=1.5",
                    "-af", "volume=0.9", "-ac", "2", str(source / "pack" / "fort.wav")], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source / "pack" / "doux.wav"),
                    "-i", str(source / "pack" / "fort.wav"), "-filter_complex", "[0][1]concat=n=2:v=0:a=1",
                    "-ac", "2", str(source / "pack" / "long.wav")], check=True)
    monkeypatch.setattr(sfx_index, "SFX_DIR", source)
    entries, _ = sfx_index.build_index(source)
    dossier = tmp_path / "public"
    assemble.copy_banque(["pack/long"], {e["id"]: e for e in entries}, dossier)
    lufs = assemble.lufs_momentane_max(dossier / "pack" / "long.mp3")
    assert lufs == pytest.approx(assemble.BANQUE_LUFS_M_CIBLE, abs=0.5)


def test_sons_en_retard_signale_les_sons_avances_avant_zero():
    alertes = assemble.sons_en_retard([[0.05, "tick"], [1.0, "fin"]], {"tick": 0.2, "fin": 0.1})
    assert len(alertes) == 1 and "tick" in alertes[0]


def test_variete_refuse_une_transition_trois_fois():
    plans = [{"entree": "cote"}, {}, {"entree": "cote"}, {}, {"entree": "cote"}]
    assert any("3 fois" in e for e in assemble._validate_variete(plans))


def test_variete_refuse_deux_fois_a_la_suite():
    assert any("à la suite" in e for e in assemble._validate_variete([{"entree": "cote"}, {"entree": "cote"}]))


def test_variete_accepte_deux_fois_separees():
    assert assemble._validate_variete([{"entree": "cote"}, {"entree": "recul"}, {"entree": "cote"}]) == []


def test_validate_refuse_un_micro_qui_n_est_pas_un_texte():
    m = {"ouverture": {"mots": ["A"], "sortie": 1.0}, "plans": [{"de": 0, "a": 2, "mode": "face"}],
         "micro": ["dictaphone"]}
    assert any("micro" in e for e in assemble.validate(m, 2.0))


def test_timbre_dji_rapproche_la_voix_des_comptes_de_la_niche():
    """A/B choisi : moins de médiums « boîte », plus de corps, de présence et d'air."""
    dji = assemble.VOIX_CORRECTION_DJI
    assert "equalizer=f=700:t=q:w=1.0:g=-3" in dji and "highshelf=f=9000:g=4" in dji
    assert assemble.VOIX_CORRECTION_DJI not in assemble.filtre_voix("dictaphone")


def test_main_continue_apres_une_exception_d_un_reel(tmp_path, capsys, monkeypatch):
    """Une exception (ffmpeg, Remotion...) d'un reel ne coupe pas la série : message, code 1, reel suivant."""
    import controle

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    vus = []

    def faux_assemble(folder):
        if folder.name == "a":
            raise subprocess.CalledProcessError(1, "ffmpeg")
        vus.append(folder.name)
        return 0

    monkeypatch.setattr(assemble, "assemble_one", faux_assemble)
    monkeypatch.setattr(controle, "main", lambda argv: 0)
    assert assemble.main([str(a), str(b)]) == 1
    assert vus == ["b"]
    assert "a : " in capsys.readouterr().err


def test_render_remotion_a_un_delai(monkeypatch, tmp_path):
    vus = []
    monkeypatch.setattr(verrou_rendu, "lancer_rendu", lambda cmd, cwd, delai: vus.append(delai))
    monkeypatch.setattr(assemble.shutil, "which", lambda name: "npx")
    assemble.render(tmp_path / "props.json", tmp_path / "brut.mp4")
    assert vus == [assemble.DELAI_RENDU]


def test_master_le_bilan_donne_le_gain_encode_apres_la_derniere_passe(monkeypatch, tmp_path):
    """Sans break, le gain suivant était affecté sans réencodage : bilan et gain réellement encodé divergeaient."""
    gains = []
    source = {"input_i": "-40.0", "input_tp": "-100.0"}
    obtenu = {"input_i": "-13.0", "input_tp": "-100.0"}  # toujours 3 dB trop bas : aucune passe ne s'arrête seule
    monkeypatch.setattr(assemble, "mesure_loudnorm", lambda path: source)
    monkeypatch.setattr(assemble, "encoder_master", lambda src, out, gain: gains.append(gain) or obtenu)
    bilan = assemble.master(tmp_path / "a.mp4", tmp_path / "b.mp4")
    assert len(gains) == assemble.MASTER_PASSES
    assert bilan["gain_db"] == round(gains[-1], 2)


def test_main_affiche_la_traceback_d_un_bug_hors_sous_processus(tmp_path, capsys, monkeypatch):
    import controle

    a = tmp_path / "a"
    a.mkdir()
    monkeypatch.setattr(assemble, "assemble_one", lambda folder: (_ for _ in ()).throw(ValueError("boum")))
    monkeypatch.setattr(controle, "main", lambda argv: 0)
    assert assemble.main([str(a)]) == 1
    assert "Traceback" in capsys.readouterr().err
