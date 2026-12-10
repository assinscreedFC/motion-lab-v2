# motion-lab

[![tests](https://github.com/assinscreedFC/motion-lab-v2/actions/workflows/tests.yml/badge.svg)](https://github.com/assinscreedFC/motion-lab-v2/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![licence](https://img.shields.io/badge/licence-MIT-green)

**Contrôle qualité mesuré pour les vidéos verticales face caméra (Reels, TikTok, Shorts), avec un dérush automatique.**

[English version](README.md)

Vous vous filmez en lisant un texte, avec beaucoup de reprises. En faire une vidéo courte veut dire, d'habitude, fouiller une timeline à la main et espérer que personne ne verra le clignement après une coupe. motion-lab fait ces étapes de façon reproductible, avec des mesures plutôt qu'à l'œil :

- **Dérush automatique depuis le texte.** Pour chaque phrase du prompteur, l'outil garde la dernière bonne prise. Il retire aussi les pauses, les « euh » et ce qui est hors texte, et coupe aux bornes des mots.
- **Clignements aux coupes.** Une coupe suivie d'yeux fermés dans les 0,2 s se lit comme un raté. L'outil la détecte (MediaPipe) et avance la prise dans un silence où les yeux sont ouverts.
- **Cadrage du visage.** Il mesure la hauteur des yeux par plan et décale la vidéo, pour que le visage reste hors des sous-titres et de l'interface de l'appli.
- **Contrôles avant publication**, avec code de sortie 1 en cas d'échec :
  - contenu dans les zones couvertes par l'interface d'Instagram et de TikTok ;
  - image figée juste avant une coupe ;
  - scène plus courte que son plan ;
  - carton de fin sur du noir ;
  - yeux fermés aux coupes ;
  - volume (LUFS).
- **Planches de relecture** (PNG) pour ce qui ne se mesure pas :
  - une frise avec images, forme d'onde, mots dits et bruitages ;
  - des planches de composition par plan ;
  - un paquet « test à l'aveugle », pour qu'un relecteur sans contexte dise ce que montre chaque scène.
- **Aides à l'assemblage Remotion.**
  - Une file de rendus avec un verrou de fichier robuste : un seul rendu à la fois, verrou d'un processus mort récupéré, arbre de processus tué au délai dépassé.
  - Traitement de la voix et mastering.

> Les commentaires, les messages et les réglages par défaut sont en **français**. La chaîne de parole est réglée pour le français : langue de Whisper, mots de remplissage, nombres en toutes lettres, aligneur. Voir [Langue](#langue).

## Comment ça s'enchaîne

```mermaid
flowchart LR
    A[rush.mp4 + prompteur.txt] --> B[derush.py<br/>Whisper contre le texte]
    B --> C[clignements.py<br/>yeux aux coupes]
    C --> D[align.py<br/>mots calés]
    D --> E[montage.json<br/>votre montage]
    E --> F[assemble.py<br/>rendu Remotion + mastering]
    F --> G[controle.py<br/>contrôles mesurés + planches]
```

`tools/reel.py` enchaîne les premières étapes pour un dossier.

## Ce qui marche seul

| Outil | Entrée | Sortie | Besoin |
|---|---|---|---|
| `derush.py` | vidéo + texte (une phrase par ligne) | `cut.mp4`, `cuts.json`, `derush.txt` | ffmpeg, faster-whisper |
| `transcribe.py` | audio | JSON mot à mot + texte horodaté | faster-whisper |
| `clignements.py` | dossier après `derush.py` | rapport ; `--appliquer --rendre` corrige | ffmpeg, modèle MediaPipe |
| `align.py` | `cut.mp4` + `cuts.json` | mots calés (`startMs`/`endMs`) | `requirements-torch.txt` |
| `phrases.py` | dossier avec `work/words.json` | `work/phrases.md`, une ligne horodatée par phrase | – |
| `respirations.py` | voix WAV + mots calés | même voix, respirations baissées, même durée | numpy |
| `sfx_index.py` | votre banque de sons `assets/sfx/` | `assets/sfx/index.json` (durée, crête, RMS, attaque, tags) | ffmpeg |
| `verrou_rendu.py` | (bibliothèque) | verrou de rendu entre processus + `lancer_rendu()` | – |
| `matte.py` | vidéo | masque alpha (RobustVideoMatting ou BiRefNet) | `requirements-torch.txt`, GPU |
| `eye_contact.py` | vidéo | regard corrigé par NVIDIA Maxine | clé NVIDIA + client NIM |

Ceux-ci demandent **votre propre projet Remotion** (non fourni) :

| Outil | Ce qu'il attend |
|---|---|
| `assemble.py` | Une composition `Reel` qui reçoit `work/props.json`, chemin du projet dans `MOTION_LAB_STUDIO`. Le format de `montage.json` suit les props de cette composition. |
| `scene_remotion.py` | Des compositions `<code>-Scene-Tall` et `<code>-Scene-Wide`. |
| `controle.py`, `marges.py`, `frise.py`, `composition.py`, `planche.py`, `aveugle.py` | Un reel assemblé par `assemble.py` (`final.mp4` + `work/props.json`). |

Ces outils sont une implémentation de référence d'un contrôle qualité mesuré. Le chemin prévu est d'adapter `assemble.py` à votre composition.

## Installation

Il faut Python 3.11 ou plus, et `ffmpeg`/`ffprobe` dans le `PATH`. Node.js ne sert qu'aux outils Remotion. Sous Linux, MediaPipe demande aussi `libegl1` et `libgles2` (`sudo apt install ffmpeg libegl1 libgles2`).

```bash
git clone https://github.com/assinscreedFC/motion-lab-v2.git motion-lab
cd motion-lab
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python tools/telecharger_modeles.py  # MediaPipe Face Landmarker (Apache 2.0), sha256 vérifié
# optionnel :
pip install -r requirements-torch.txt  # align.py, matte.py
cp .env.example .env                    # seulement pour eye_contact.py (clé NVIDIA)
```

Pas de GPU NVIDIA ? Whisper vise CUDA par défaut. Pour le faire tourner sur le processeur :

```bash
export MOTION_LAB_WHISPER_DEVICE=cpu MOTION_LAB_WHISPER_COMPUTE=int8   # plus lent, marche partout
```

## Démarrage rapide : dérush d'une prise

```bash
mkdir -p reels/demo/rush
cp ma_prise.mp4 reels/demo/rush/
printf "Première phrase du texte.\nDeuxième phrase.\n" > reels/demo/prompteur.txt

python tools/derush.py reels/demo/rush/ma_prise.mp4 reels/demo/prompteur.txt reels/demo/work
# -> reels/demo/work/cut.mp4    le montage
# -> reels/demo/work/derush.txt la prise gardée pour chaque phrase, et pourquoi
```

Le texte peut porter des balises de jeu (`[pause]`, `[monte]`…), retirées avant la comparaison. `--reuse` évite de retranscrire ; le cache est invalidé si la vidéo change.

Chaîne complète pour un dossier (dérush, clignements, regard, mots calés) :

```bash
python tools/reel.py reels/demo
```

## Réglages

Tous les réglages sont des variables d'environnement optionnelles (voir `.env.example`).

| Variable | Défaut | Rôle |
|---|---|---|
| `MOTION_LAB_WHISPER_MODEL` | `large-v3` | modèle faster-whisper |
| `MOTION_LAB_WHISPER_DEVICE` | `cuda` | `cuda`, `cpu` ou `auto` |
| `MOTION_LAB_WHISPER_COMPUTE` | `float16` | `int8` sur processeur, par exemple |
| `MOTION_LAB_LANGUAGE` | `fr` | langue de Whisper |
| `MOTION_LAB_STUDIO` | `./studio` | chemin du projet Remotion |
| `MOTION_LAB_PYTHON`, `MOTION_LAB_PYTHON_TORCH` | `.venv`, `.venv-matting` s'ils existent, sinon le Python courant | interpréteurs lancés par `reel.py` |
| `DEEP_FILTER` | `deep-filter` du `PATH` | débruitage de la voix par [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) (optionnel) |
| `NVIDIA_API_KEY` | – | `eye_contact.py` seulement |

## Langue

`MOTION_LAB_LANGUAGE` change la langue écoutée par Whisper. Certaines parties restent propres au français :

- la liste des mots de remplissage de `derush.py` ;
- les nombres en toutes lettres (`num2words` en français) ;
- le modèle wav2vec2 VoxPopuli FR d'`align.py`.

Les contributions qui les rendent réglables sont bienvenues.

## Tests

```bash
pip install -r requirements-dev.txt
python tools/telecharger_modeles.py
python -m pytest tests -q --cov=tools     # ~470 tests, ~89 % de couverture, 1 à 2 min
python -m ruff check tools tests
```

Les vidéos de test sont générées par ffmpeg (`testsrc`, `sine`) : aucun média dans le dépôt. Les tests qui demandent le projet Remotion, torchaudio ou DeepFilterNet sont ignorés s'ils manquent. La CI tourne sous Ubuntu, le développement se fait sous Windows.

## Sécurité des dépendances optionnelles

- `matte.py` charge BiRefNet avec `trust_remote_code=True`. Le code Python du dossier `BIREFNET_DIR` est exécuté : n'utilisez qu'un modèle officiel, à une révision épinglée.
- `matte.py` et `om.py` importent du code cloné dans `vendor/` (RobustVideoMatting, OpenMontage), qui tourne avec vos droits. Clonez-les depuis leurs dépôts officiels. OpenMontage est sous AGPL-3.0, une licence différente de celle de ce dépôt ; il n'est pas redistribué ici.
- `eye_contact.py` passe la clé NVIDIA au client NIM par `--api-key` : la clé est visible dans la liste des processus. Évitez les machines partagées.

## Licence

- Code : [MIT](LICENSE).
- Police IBM Plex Mono : SIL OFL 1.1 (`fonts/OFL.txt`).
- Modèle MediaPipe Face Landmarker : Apache 2.0, téléchargé, non fourni.
- Aucun bruitage n'est distribué : apportez votre banque.
