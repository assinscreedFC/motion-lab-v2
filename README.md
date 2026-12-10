# motion-lab

Chaîne d'outils Python pour fabriquer des vidéos verticales (1080x1920) à partir d'une prise face caméra : dérush automatique, contrôles de qualité mesurés, assemblage final.

## Ce que fait la chaîne

- **Dérush** (`derush.py`, `transcribe.py`, `phrases.py`) : transcription Whisper, comparaison au texte du prompteur, retrait des hésitations et des reprises, découpe fine aux bornes des mots.
- **Clignements et regard** (`clignements.py`, `eye_contact.py`) : détection des yeux fermés juste après un saut de prise (MediaPipe), avance de la prise dans un silence ; correction du regard par l'API NVIDIA Maxine Eye Contact (optionnelle).
- **Calage des mots** (`align.py`, `mots_piece.py`) : alignement forcé mot à mot, timing des syllabes.
- **Cadrage du visage** (`cadrage.py`) : mesure de la hauteur des yeux par plan et décalage de la vidéo.
- **Contrôle** (`controle.py`, `marges.py`, `frise.py`, `composition.py`, `planche.py`, `aveugle.py`) : scène trop courte, gel avant une coupe, carton sur du noir, contenu hors des marges des réseaux, yeux fermés aux coupes, volume (LUFS), yeux hors cadrage ; planches PNG à relire.
- **Assemblage** (`assemble.py`, `scene_remotion.py`, `verrou_rendu.py`, `sfx_index.py`, `respirations.py`) : fiche `montage.json` vers rendu Remotion, traitement de la voix, mastering (-10 LUFS, limiteur), contrôles. Un verrou de fichier garantit un seul rendu Remotion à la fois.
- Divers : `matte.py` (détourage vidéo, RVM / BiRefNet), `om.py` (appel d'outils d'analyse OpenMontage installés à part).

## Prérequis

- Python 3.11 ou plus (testé en 3.13)
- `ffmpeg` et `ffprobe` dans le PATH
- Node.js (`npx`) et un **projet Remotion** pour `assemble.py` et `scene_remotion.py` : ce dépôt ne le contient pas. Il est attendu dans `studio/` (ou à l'emplacement donné par `MOTION_LAB_STUDIO`) avec une composition `Reel` et, pour les scènes, des compositions `<code>-Scene-Tall` / `<code>-Scene-Wide`.
- Optionnel : [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) (`deep-filter`, ou variable `DEEP_FILTER`) pour le débruitage de la voix ; clients NIM de NVIDIA dans `tools/nim-clients/eye-contact` et clé dans `.env` pour le regard.

## Installation

```bash
python -m venv .venv
.venv/Scripts/activate        # Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
python tools/telecharger_modeles.py   # modèle MediaPipe Face Landmarker (Apache 2.0), sha256 vérifié
cp .env.example .env                  # seulement si vous utilisez le regard NVIDIA
```

`reel.py` lance certaines étapes avec un interpréteur dédié : `MOTION_LAB_PYTHON` (défaut `.venv/Scripts/python.exe`) et `MOTION_LAB_PYTHON_TORCH` (défaut `.venv-matting/Scripts/python.exe`, environnement avec `torchaudio`).

## Utilisation

Un reel est un dossier `reels/<nom>/` avec `rush/<vidéo>` et `prompteur.txt`.

```bash
python -I tools/reel.py reels/<nom>              # dérush, clignements, regard, calage des mots -> work/
python tools/assemble.py reels/<nom>             # montage.json -> rendu Remotion -> mastering -> final.mp4
python tools/controle.py reels/<nom>             # contrôles ; code de sortie 1 en cas d'échec
python tools/scene_remotion.py rendre <code> H02:tall   # rendre une scène à la file
python tools/telecharger_modeles.py              # (re)télécharger le modèle de visage
```

Les sorties de contrôle (planches, frise) sont écrites dans `reels/<nom>/work/controle/`.
Les sons sont pris dans une banque `assets/sfx/` que vous fournissez (`tools/sfx_index.py` en construit l'index) ; aucun son n'est distribué ici.

## Tests

```bash
pip install -r requirements-dev.txt
python tools/telecharger_modeles.py
python -m pytest tests -q -p no:cacheprovider --cov=tools --cov-report=term
python -m ruff check tools tests
```

Deux tests comparent les noms de sons et de transitions au code TypeScript du projet Remotion ; ils sont ignorés si ce projet est absent.

## Sécurité des dépendances optionnelles

- `matte.py` charge BiRefNet avec `trust_remote_code=True` : le code Python du dossier `BIREFNET_DIR` est exécuté. N'utilisez qu'un modèle de source sûre (dépôt officiel, révision épinglée).
- `matte.py` et `om.py` importent du code cloné dans `vendor/` (RobustVideoMatting, OpenMontage), qui tourne avec vos droits. Clonez-les depuis leurs dépôts officiels. OpenMontage est sous AGPL-3.0, une licence différente de celle de ce dépôt : il n'est pas redistribué ici.
- `eye_contact.py` passe la clé NVIDIA en argument `--api-key` au client NIM : elle est visible dans la liste des processus de la machine. Ne l'utilisez pas sur une machine partagée.

## Licences

Code : MIT (`LICENSE`). Police IBM Plex Mono : SIL OFL 1.1 (`fonts/OFL.txt`). Modèle Face Landmarker : Apache 2.0 (Google, téléchargé).
