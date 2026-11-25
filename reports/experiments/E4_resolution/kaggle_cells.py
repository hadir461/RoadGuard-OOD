# %% Cellule 1 : inputs existants et intégrité ; aucune validation de modèle
from pathlib import Path
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version

INPUT = Path('/kaggle/input')
assert INPUT.is_dir(), 'Cellules destinées à Kaggle uniquement'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


toolkits = [p.parent for p in INPUT.rglob('e4_protocol.json')
            if json.loads(p.read_text()) .get('schema') == 'roadguard_E4_v1']
print('Toolkits E4 disponibles :', toolkits)
assert len(toolkits) == 1, 'Attacher exactement un E4_kaggle_toolkit extrait'
TOOLS = toolkits[0].resolve()
protocol = json.loads((TOOLS / 'e4_protocol.json').read_text())
for name, expected in protocol['scripts_sha256'].items():
    assert sha(TOOLS / name) == expected, f'Script modifié : {name}'
sys.path.insert(0, str(TOOLS))
import e4_validate as e4

roots = sorted({p.parent.parent.resolve() for p in INPUT.rglob('images/val')
                if p.is_dir() and (p.parent.parent / 'labels/val').is_dir()})
print('Racines de validation disponibles :', roots)
assert len(roots) == 1, 'Attacher un seul dataset existant avec sa validation ID ; ne pas reconstruire les données'
DATA = roots[0]
expected_sha = 'ba69e6f703a7a3bf4b08019ea6870bb6c2a9ddf500f0859f8723dc5f66819731'
weights = [p for name in ('best.pt', 'B2_best.pt') for p in INPUT.rglob(name)
           if sha(p) == expected_sha]
print('Checkpoints B2 conformes :', weights)
assert len(weights) == 1, 'Attacher un seul checkpoint B2 conforme au SHA figé'
WEIGHTS = weights[0].resolve()
assert version('ultralytics') == '8.4.211', 'Installer la version exacte dans Kaggle avant de continuer'
_, integrity = e4.verify(TOOLS, DATA, WEIGHTS)
print(json.dumps(integrity, indent=2))

# %% Cellule 2 : deux validations seulement, APRÈS validation humaine
HUMAN_APPROVED = False  # Mettre True uniquement après validation explicite.
assert HUMAN_APPROVED, 'STOP : aucune exécution E4 sans validation humaine'
BATCH = 16  # Une seule valeur pour 640 ET 896. Aucun ajustement automatique.
RUNS = Path('/kaggle/working/roadguard_E4')
LOG = Path('/kaggle/working/E4_console.log')
assert not RUNS.exists() and not LOG.exists(), 'Conserver les sorties antérieures, choisir de nouveaux chemins'
with LOG.open('x', encoding='utf-8') as console:
    completed = subprocess.run(
        [sys.executable, str(TOOLS / 'e4_validate.py'), '--toolkit', str(TOOLS),
         '--root', str(DATA), '--checkpoint', str(WEIGHTS), '--output', str(RUNS),
         '--batch', str(BATCH), '--approved'],
        stdout=console, stderr=subprocess.STDOUT)
print(LOG.read_text(encoding='utf-8')[-8000:])
completed.check_returncode()

# %% Cellule 3 : comparaison des seuls résultats réels sauvegardés
COMPARISON = Path('/kaggle/working/roadguard_E4_comparison')
subprocess.run(
    [sys.executable, str(TOOLS / 'e4_compare.py'),
     '--run640', str(RUNS / 'E4_B2_640/e4_metrics.json'),
     '--run896', str(RUNS / 'E4_B2_896/e4_metrics.json'),
     '--output', str(COMPARISON)], check=True)
print('À télécharger :', RUNS, COMPARISON, LOG)
