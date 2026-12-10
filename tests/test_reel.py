import subprocess
from pathlib import Path

import pytest
import reel


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "rush").mkdir()
    (tmp_path / "rush" / "prise.MP4").write_bytes(b"")
    (tmp_path / "prompteur.txt").write_text("Le lait.", encoding="utf-8")
    return tmp_path


def _ecrire_sorties(folder):
    (folder / "work").mkdir(exist_ok=True)
    for name in ("cut.mp4", "cuts.json", "clignements.txt", "cut_eyes.mp4", "words.json"):
        (folder / "work" / name).write_bytes(b"x")


def test_find_rush_single_video(folder):
    assert reel.find_rush(folder).name == "prise.MP4"


def test_find_rush_errors(tmp_path):
    (tmp_path / "rush").mkdir()
    with pytest.raises(FileNotFoundError):
        reel.find_rush(tmp_path)
    (tmp_path / "rush" / "a.mp4").write_bytes(b"")
    (tmp_path / "rush" / "b.mov").write_bytes(b"")
    with pytest.raises(ValueError, match="plusieurs"):
        reel.find_rush(tmp_path)


def test_steps_require_prompteur(folder):
    (folder / "prompteur.txt").unlink()
    with pytest.raises(FileNotFoundError, match="prompteur"):
        reel.steps(folder)


def test_steps_chain_outputs(folder):
    names = [s.name for s in reel.steps(folder)]
    assert names == list(reel.STEP_NAMES)
    clignements, regard = reel.steps(folder)[1:3]
    assert str(folder / "work" / "cut.mp4") in regard.command
    assert "--appliquer" in clignements.command and "-I" not in clignements.command  # mediapipe : site utilisateur


def test_to_run_skips_done_steps_but_redoes_what_follows_a_redone_one(folder):
    work = folder / "work"
    work.mkdir()
    (work / "cut_eyes.mp4").write_bytes(b"x")
    (work / "words.json").write_text("[]")
    plan = reel.to_run(reel.steps(folder), force=False, until=None)
    assert [s.name for s in plan] == ["derush", "clignements", "regard", "mots"]
    (work / "cut.mp4").write_bytes(b"x")
    assert [s.name for s in reel.to_run(reel.steps(folder), False, None)] == ["derush", "clignements", "regard", "mots"]
    (work / "cuts.json").write_text("{}")  # dérush complet seulement avec ses deux sorties
    (work / "clignements.txt").write_text("x")
    assert reel.to_run(reel.steps(folder), force=False, until=None) == []


def test_to_run_force_and_until(folder):
    plan = reel.to_run(reel.steps(folder), force=True, until="regard")
    assert [s.name for s in plan] == ["derush", "clignements", "regard"]


def test_main_runs_steps_and_stops_on_failure(folder, monkeypatch):
    calls = []

    def fake_run(cmd, cwd, check):
        calls.append(cmd)
        _ecrire_sorties(folder)
        return subprocess.CompletedProcess(cmd, 1 if len(calls) == 2 else 0)

    monkeypatch.setattr(reel.subprocess, "run", fake_run)
    assert reel.main([str(folder)]) == 1
    assert len(calls) == 2


def test_main_reports_missing_rush(tmp_path, capsys):
    assert reel.main([str(tmp_path)]) == 1
    assert "aucune vidéo" in capsys.readouterr().err


def test_main_nothing_to_do(folder, capsys):
    work = folder / "work"
    work.mkdir()
    for name in ("cut.mp4", "cuts.json", "clignements.txt", "cut_eyes.mp4", "words.json"):
        (work / name).write_bytes(b"x")
    assert reel.main([str(folder)]) == 0
    assert "rien à refaire" in capsys.readouterr().out


def test_main_resolves_relative_folder(folder, monkeypatch):
    seen = []
    monkeypatch.chdir(folder.parent)
    monkeypatch.setattr(
        reel.subprocess, "run",
        lambda cmd, cwd, check: seen.append(cmd) or _ecrire_sorties(folder) or subprocess.CompletedProcess(cmd, 0),
    )
    assert reel.main([folder.name, "--until", "derush"]) == 0
    assert str(folder.resolve() / "prompteur.txt") in seen[0]


def test_step_with_empty_output_is_not_done(tmp_path):
    """Maxine surchargé laissait un cut_eyes.mp4 vide, pris pour une étape faite."""
    sortie = tmp_path / "cut_eyes.mp4"
    sortie.write_bytes(b"")
    assert not reel.Step("regard", (sortie,), []).done
    sortie.write_bytes(b"x")
    assert reel.Step("regard", (sortie,), []).done


def test_main_s_arrete_quand_une_etape_finit_sans_sortie(folder, monkeypatch, capsys):
    """Maxine surchargé sortait en code 0 en laissant cut_eyes.mp4 vide, et reel.py disait « prêt »."""
    monkeypatch.setattr(reel.subprocess, "run", lambda cmd, cwd, check: subprocess.CompletedProcess(cmd, 0))
    assert reel.main([str(folder), "--until", "derush"]) == 1
    assert "sans sortie" in capsys.readouterr().err


def test_interpreteur_variable_puis_venv_puis_courant(tmp_path, monkeypatch):
    import sys

    monkeypatch.setattr(reel, "ROOT", tmp_path)
    monkeypatch.delenv("MOTION_LAB_PYTHON", raising=False)
    assert reel.interpreteur("MOTION_LAB_PYTHON", ".venv") == Path(sys.executable)
    linux = tmp_path / ".venv" / "bin" / "python"
    linux.parent.mkdir(parents=True)
    linux.touch()
    assert reel.interpreteur("MOTION_LAB_PYTHON", ".venv") == linux
    monkeypatch.setenv("MOTION_LAB_PYTHON", "/opt/py")
    assert reel.interpreteur("MOTION_LAB_PYTHON", ".venv") == Path("/opt/py")
