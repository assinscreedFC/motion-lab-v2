import eye_contact as ec


def test_main_refuse_sans_cle(monkeypatch, capsys):
    monkeypatch.setattr(ec, "load_dotenv", lambda path: None)
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    assert ec.main("a.mp4", "b.mp4") == 1
    assert "NVIDIA_API_KEY manquante" in capsys.readouterr().err


def test_main_lance_le_client_avec_la_cle_et_rend_son_code(monkeypatch, tmp_path):
    vus = {}
    monkeypatch.setattr(ec, "load_dotenv", lambda path: None)
    monkeypatch.setenv("NVIDIA_API_KEY", " nvapi-secret ")
    monkeypatch.setattr(ec.subprocess, "run",
                        lambda cmd, cwd: vus.update(cmd=cmd, cwd=cwd) or type("R", (), {"returncode": 7})())
    assert ec.main(str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")) == 7
    assert vus["cmd"][vus["cmd"].index("--api-key") + 1] == "nvapi-secret"
    assert vus["cwd"] == ec.CLIENT_DIR and vus["cmd"][vus["cmd"].index("--function-id") + 1] == ec.FUNCTION_ID
