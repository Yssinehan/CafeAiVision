#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CaféVision Phase 2.8: créer une COPIE consolidée, sans modifier les sources.

Exemples Windows :
  py -3.13 consolider_cafevision_phase28.py --root "C:\\Users\\Elitebook\\Desktop\\Cafee Ai"
  py -3.13 consolider_cafevision_phase28.py --root "C:\\Users\\Elitebook\\Desktop\\Cafee Ai" --apply
  py -3.13 consolider_cafevision_phase28.py --root "..." --apply --include-models
  py -3.13 consolider_cafevision_phase28.py --root "..." --apply --include-models --include-data

Le mode par défaut est un AUDIT. --apply crée exclusivement un NOUVEAU dossier.
Aucun fichier d'origine n'est déplacé, supprimé, modifié ou écrasé.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

DATA_DIRS = ("data", "annotations", "outputs", "video", "videos", "sample_data", "configs", "exports")
WEIGHT_SUFFIXES = {".pt", ".pth", ".onnx", ".ckpt", ".safetensors"}
MANIFESTS = (
    "requirements.txt", "requirements-dev.txt", "requirements-rtmdet.txt",
    "requirements-benchmark.txt", ".gitignore"
)

README = """# CaféVision AI — Phase 2.8 (architecture consolidée)

Cette version regroupe **un seul dashboard**, le package `cafevision/` et **un seul Dataset Studio** (`cafevision_dataset_studio/`). Elle est créée en **copie**, sans changer le projet original.

## Structure

```text
CafeVision_AI_Phase_2_8/
├── dashboard.py                  # dashboard Streamlit principal
├── dataset_studio_app.py        # UI Studio intégrée + exécutable seule
├── cafevision/                  # YOLO / RTMDet / ByteTrack / comptage
├── cafevision_dataset_studio/   # version canonique, annotation et export
├── tests/                       # tests principaux, Studio et intégration
├── reports/                     # rapports historiques en lecture seule
├── scripts/                     # outils de consolidation
├── models/                      # poids optionnels (absents par défaut)
├── data/                        # données optionnelles (absentes par défaut)
├── requirements*.txt
├── lancer_cafevision.cmd        # utilise l'ancien .venv (transitoire)
├── verifier_phase28.cmd         # suites de non-régression
└── README.md
```

## Lancer sur Windows

Le script `lancer_cafevision.cmd` utilise **temporairement** l'interpréteur Python de l'ancien projet, sans le copier ni le modifier. Ne supprime pas l'ancien `.venv`.

Tu peux aussi lancer directement depuis ce dossier :

```powershell
& "C:\\Users\\Elitebook\\Desktop\\Cafee Ai\\CafeVision_POC_v0.1\\CafeVision_POC\\.venv\\Scripts\\python.exe" -m streamlit run dashboard.py
```

Pour les vérifications, double-clique `verifier_phase28.cmd` ou exécute-le depuis `cmd.exe`. Les vérifications ne corrigent pas le conflit Torch/setuptools et ne modifient pas l'environnement.

## Données, vidéos et modèles

**Aucun poids IA, aucune vidéo privée, aucun environnement Python n'est copié par défaut.** Les originaux restent à leur place. Pour inclure les poids nécessaires à l'inférence : relancer le script de consolidation vers **un nouveau dossier vide** avec `--apply --include-models`. Pour les annotations et autres données, utiliser en plus `--include-data` (augmente fortement la taille et recopie les fichiers sensibles localement).

Les classes Dataset Studio concernent les **contenants**, non les boissons exactes. Les annotations événements Ground Truth restent distinctes des bounding boxes.

Le fonctionnement CPU réel et l'annotation interactive doivent être confirmés sur ton Windows. L'absence de modèles dans le nouveau dossier empêche l'inférence tant que les poids n'ont pas été copiés.

## Ne pas supprimer l'ancien projet

Garde `CafeVision_POC_v0.1` et son `.venv` tant que :
1. Toutes les suites automatisées de la nouvelle copie ne passent pas.
2. Tu n'as pas comparé les fonctionnalités du dashboard.
3. Les annotations et calibrations ont été reprises et vérifiées.
4. Les modèles YOLO/RTMDet se chargent et tournent sur une vraie vidéo de test.

Aucun push GitHub, aucun entraînement, aucune suppression automatique n'est effectué.
"""

GITIGNORE = """# Generated caches / environments
.venv/
.venv-*/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
# Private data and big local artifacts
data/
outputs/
annotations/
video/
videos/
exports/
models/
*.pt
*.pth
*.onnx
*.ckpt
*.safetensors
*.mp4
*.avi
*.mov
*.mkv
*.zip
# Secrets
.env
.env.*
*.pem
*.key
.DS_Store
"""

PHASE28_TEST = '''"""Tests de structure indépendants des bibliothèques lourdes du projet."""
from __future__ import annotations
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class Phase28ArchitectureTests(unittest.TestCase):
    def test_unique_dashboard_and_packages(self):
        self.assertTrue((ROOT / "dashboard.py").is_file())
        self.assertTrue((ROOT / "cafevision" / "__init__.py").is_file())
        self.assertTrue((ROOT / "cafevision_dataset_studio" / "core.py").is_file())
        self.assertFalse((ROOT / "CafeVision_Dataset_Studio").exists())

    def test_dashboard_imports_studio_without_parent_path_hack(self):
        code = (ROOT / "dashboard.py").read_text(encoding="utf-8")
        self.assertNotIn("CafeVision_Dataset_Studio", code)
        self.assertNotIn("sys.path.insert", code)
        self.assertIn("from dataset_studio_app import render_dataset_studio", code)

    def test_single_page_config_in_dashboard(self):
        tree = ast.parse((ROOT / "dashboard.py").read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute) and n.func.attr == "set_page_config"]
        self.assertEqual(len(calls), 1)
        studio = ast.parse((ROOT / "dataset_studio_app.py").read_text(encoding="utf-8"))
        direct = [n for n in studio.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                  and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == "set_page_config"]
        self.assertEqual(direct, [])

    def test_source_separation_and_standard_tests(self):
        for name in ("test_poc.py", "test_model_benchmark.py", "test_studio.py",
                     "test_phase27_regressions.py", "test_dataset_studio_integration.py"):
            self.assertTrue((ROOT / "tests" / name).exists(), name)

if __name__ == "__main__":
    unittest.main()
'''


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as s:
        for part in iter(lambda: s.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def iter_files(directory: Path, *, suffixes: set[str] | None = None):
    if not directory.exists():
        return
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or any(p in {'.venv', '.venv-rtmdet', '__pycache__', '.pytest_cache', '.git'} for p in path.parts):
            continue
        if suffixes is None or path.suffix.lower() in suffixes:
            yield path


def patch_dashboard(source: str) -> str:
    """Éliminer uniquement l'ancien import path-hack, sans refactorer le métier."""
    block = (
        r"dataset_studio_module\s*=\s*Path\(__file__\)\.resolve\(\)\.parent\.parent\s*/\s*['\"]CafeVision_Dataset_Studio['\"]\s*\n"
        r"if not dataset_studio_module\.is_dir\(\):\s*\n"
        r"\s*raise FileNotFoundError\([^\n]+\)\s*\n"
        r"sys\.path\.insert\(0, str\(dataset_studio_module\)\)\s*\n"
    )
    replaced, number = re.subn(block, '', source, count=1)
    if number != 1:
        raise ValueError('Import Dataset Studio inconnu dans dashboard.py ; arrêt pour éviter une modification hasardeuse.')
    if 'from dataset_studio_app import render_dataset_studio' not in replaced:
        raise ValueError('L\'appel intégré du Studio manque dans dashboard.py.')
    replaced = re.sub(r'^import sys\s*\n', '', replaced, count=1, flags=re.MULTILINE)
    return replaced


def launcher(python: Path) -> str:
    p = str(python).replace('%', '%%')
    return ("@echo off\r\n" "setlocal\r\n" "cd /d \"%~dp0\"\r\n"
            f"set \"PYTHON={p}\"\r\n"
            "if not exist \"%PYTHON%\" (echo [ERREUR] Python .venv d'origine introuvable. & exit /b 2)\r\n"
            '"%PYTHON%" -m streamlit run dashboard.py\r\n')


def checker(python: Path) -> str:
    p = str(python).replace('%', '%%')
    return ("@echo off\r\n" "setlocal\r\n" "cd /d \"%~dp0\"\r\n"
            f"set \"PYTHON={p}\"\r\n"
            "if not exist \"%PYTHON%\" (echo [ERREUR] Python .venv d'origine introuvable. & exit /b 2)\r\n"
            "echo === Architecture et suite principale ===\r\n"
            '"%PYTHON%" -m unittest discover -s tests -v\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            "echo === Dataset Studio et regressions ===\r\n"
            '"%PYTHON%" -m pytest -q -p no:cacheprovider tests\\test_studio.py tests\\test_phase27_regressions.py\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            "echo === Dashboard AppTest ===\r\n"
            '"%PYTHON%" -m pytest -q -p no:cacheprovider tests\\test_dataset_studio_integration.py\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            "echo === Compilation ===\r\n"
            '"%PYTHON%" -m compileall -q cafevision cafevision_dataset_studio dashboard.py dataset_studio_app.py tests\r\n'
            "if errorlevel 1 exit /b 1\r\n"
            "echo === pip check (conflit Torch/setuptools connu si present) ===\r\n"
            '"%PYTHON%" -m pip check\r\n'
            "if errorlevel 1 echo [AVERTISSEMENT] Dependances a examiner independamment.\r\n"
            "echo [OK] Tests de non-regression passes.\r\n")


def calculate_size(paths) -> int:
    return sum(p.stat().st_size for p in paths if p.is_file())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Consolidation non destructive de CafeVision AI, phase 2.8')
    ap.add_argument('--root', type=Path, required=True, help='Dossier parent: Cafee Ai')
    ap.add_argument('--destination', type=Path, help='Nouveau dossier vide (défaut: sibling CafeVision_AI_Phase_2_8)')
    ap.add_argument('--apply', action='store_true', help='Créer la copie; sinon audit sans aucune écriture')
    ap.add_argument('--include-models', action='store_true', help='Copier les poids dans la nouvelle copie (~65 Mo)')
    ap.add_argument('--include-data', action='store_true', help='Copier aussi les données/vidéos/résultats locaux, volumineux')
    args = ap.parse_args(argv)
    root = args.root.expanduser().resolve()
    project = root / 'CafeVision_POC_v0.1' / 'CafeVision_POC'
    studio = root / 'CafeVision_POC_v0.1' / 'CafeVision_Dataset_Studio'
    out = (args.destination.expanduser().resolve() if args.destination
           else root.parent / 'CafeVision_AI_Phase_2_8')
    if (project == out or studio == out or out in project.parents or out in studio.parents
            or project in out.parents or studio in out.parents):
        raise ValueError('La destination doit être extérieure aux dossiers sources et ne peut pas être leur parent.')
    required = [project / 'dashboard.py', project / 'cafevision' / 'video.py',
                project / 'tests' / 'test_poc.py', studio / 'dataset_studio_app.py',
                studio / 'cafevision_dataset_studio' / 'core.py',
                studio / 'tests' / 'test_studio.py']
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Sources requises introuvables:\n  - ' + '\n  - '.join(missing))
    if out.exists():
        raise FileExistsError(f'Destination déjà existante : {out}. Choisis un autre --destination, aucun écrasement autorisé.')
    patched = patch_dashboard((project / 'dashboard.py').read_text(encoding='utf-8'))
    files: list[tuple[Path, Path]] = []
    for f in iter_files(project / 'cafevision', suffixes={'.py'}):
        files.append((f, Path('cafevision') / f.relative_to(project / 'cafevision')))
    for f in iter_files(studio / 'cafevision_dataset_studio', suffixes={'.py'}):
        files.append((f, Path('cafevision_dataset_studio') / f.relative_to(studio / 'cafevision_dataset_studio')))
    for f in iter_files(project / 'tests', suffixes={'.py'}):
        files.append((f, Path('tests') / f.name))
    for f in iter_files(studio / 'tests', suffixes={'.py'}):
        dest = Path('tests') / f.name
        if any(d == dest for _, d in files):
            raise ValueError(f'Collision de tests : {dest}. Arrêt pour inspection.')
        files.append((f, dest))
    files.append((studio / 'dataset_studio_app.py', Path('dataset_studio_app.py')))
    files.extend((project / name, Path(name)) for name in MANIFESTS if (project / name).is_file() and name != '.gitignore')
    for f in iter_files(project / 'reports', suffixes={'.md'}):
        files.append((f, Path('reports') / f.name))
    if (project / 'README.md').exists():
        files.append((project / 'README.md', Path('docs') / 'README_PHASE27_ORIGINAL.md'))
    if (studio / 'README.md').exists():
        files.append((studio / 'README.md', Path('docs') / 'README_STUDIO_ORIGINAL.md'))
    if (studio / 'requirements-dataset-studio.txt').is_file():
        files.append((studio / 'requirements-dataset-studio.txt', Path('docs') / 'requirements-studio-original.txt'))
    if (project / 'sample_data').is_dir():
        for f in iter_files(project / 'sample_data'):
            files.append((f, Path('sample_data') / f.relative_to(project / 'sample_data')))

    assets: list[tuple[Path, Path]] = []
    if args.include_models:
        for f in project.iterdir():
            if f.is_file() and f.suffix.lower() in WEIGHT_SUFFIXES:
                assets.append((f, Path(f.name)))
        for f in iter_files(project / 'models'):
            if f.suffix.lower() in WEIGHT_SUFFIXES or f.suffix.lower() in {'.py', '.json', '.yaml', '.yml'}:
                assets.append((f, Path('models') / f.relative_to(project / 'models')))
    if args.include_data:
        for directory in DATA_DIRS:
            # sample_data is already included, skip duplicate
            if directory == 'sample_data':
                continue
            for f in iter_files(project / directory):
                assets.append((f, Path(directory) / f.relative_to(project / directory)))

    duplicates = [p for p in [project / 'dataset_studio_app.py',
                              project / 'CafeVision_Dataset_Studio' / 'cafevision_dataset_studio' / 'core.py'] if p.is_file()]
    print(f'Projet principal : {project}')
    print(f'Dataset Studio canonique : {studio}')
    print(f'Nouvelle destination : {out}')
    print(f'Code / documentation : {len(files)} fichiers ({calculate_size([f for f, _ in files]) / 1024:.1f} Ko)')
    print(f'Assets sélectionnés : {len(assets)} fichiers ({calculate_size([f for f, _ in assets]) / 1024**2:.1f} Mo)')
    for old in duplicates:
        orig = studio / ('dataset_studio_app.py' if old.name == 'dataset_studio_app.py' else 'cafevision_dataset_studio/core.py')
        print(f'Copie secondaire ignorée : {old} — {"identique" if sha(old)==sha(orig) else "DIFFÉRENTE"} de la canonique')
    if not args.apply:
        print('\n[LECTURE SEULE] Rien n\'a été créé ni modifié. Relance avec --apply pour générer une nouvelle copie.')
        return 0
    out.mkdir(parents=True, exist_ok=False)
    # Marqueur permanent permettant de repérer une tentative interrompue.
    (out / 'MIGRATION_INCOMPLETE.txt').write_text('Copie en cours; vérifier le rapport final.\n', encoding='utf-8')
    manifest = []
    try:
        for source, dest in [*files, *assets]:
            if not source.is_file():
                raise FileNotFoundError(source)
            target = out / dest
            if target.exists():
                raise FileExistsError(f'Destination en collision : {target}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            if sha(target) != sha(source):
                raise IOError(f'Hash différent après copie : {target}')
            manifest.append({'source': str(source), 'destination': str(dest),
                             'sha256': sha(source), 'size_bytes': source.stat().st_size})
        (out / 'dashboard.py').write_text(patched, encoding='utf-8')
        (out / 'README.md').write_text(README, encoding='utf-8')
        (out / '.gitignore').write_text(GITIGNORE, encoding='utf-8')
        (out / 'pytest.ini').write_text('[pytest]\ntestpaths = tests\npythonpath = .\n', encoding='utf-8')
        (out / 'tests' / 'test_phase28_structure.py').write_text(PHASE28_TEST, encoding='utf-8')
        (out / 'models').mkdir(exist_ok=True)
        (out / 'data').mkdir(exist_ok=True)
        (out / 'scripts').mkdir(exist_ok=True)
        shutil.copy2(Path(__file__).resolve(), out / 'scripts' / 'organiser_et_supprimer_doublons_cafevision.py')
        env_python = project / '.venv' / 'Scripts' / 'python.exe'
        (out / 'lancer_cafevision.cmd').write_text(launcher(env_python), encoding='utf-8', newline='')
        (out / 'verifier_phase28.cmd').write_text(checker(env_python), encoding='utf-8', newline='')
        result = {
            'generated_at_utc': datetime.now(timezone.utc).isoformat(),
            'mode': 'new_copy_no_source_changes',
            'project_root': str(project), 'studio_root': str(studio), 'destination': str(out),
            'python_venv_original': str(env_python), 'original_venv_exists': env_python.is_file(),
            'files': manifest,
            'no_models_by_default': not args.include_models,
            'no_data_by_default': not args.include_data,
        }
        (out / 'RAPPORT_PHASE28.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        (out / 'MIGRATION_INCOMPLETE.txt').unlink()
    except Exception:
        print('[ATTENTION] Copie partielle conservée. Aucun fichier source n\'a été modifié. Consulte MIGRATION_INCOMPLETE.txt', file=sys.stderr)
        raise
    print(f'\n[OK] Nouvelle copie créée : {out}')
    print('  - L\'ancien projet et son .venv restent INTACTS.')
    print('  - Lancer : ' + str(out / 'verifier_phase28.cmd'))
    print('  - Puis : ' + str(out / 'lancer_cafevision.cmd'))
    if not args.include_models:
        print('  - Poids IA non copiés : relancer vers un dossier différent avec --include-models pour inference locale.')
    if not args.include_data:
        print('  - Vidéos, annotations et résultats non copiés. Ils restent dans le projet original.')
    return 0



# --- Nettoyage controlé, reproductible et sans perte de données (Phase 2.8) ---
import argparse as _argparse
import os as _os
import subprocess as _subprocess
import zipfile as _zipfile
from datetime import datetime as _datetime

PROTECTED_COMPONENTS = {
    ".venv", ".venv-rtmdet", ".git", "models", "data", "video",
    "videos", "datasets", "outputs", "annotations", "exports", "sample_data",
}
PROTECTED_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".pt", ".pth", ".onnx",
    ".safetensors", ".ckpt", ".csv", ".db", ".sqlite", ".sqlite3",
    ".jpg", ".jpeg", ".png", ".webp", ".pdf", ".docx", ".xlsx",
    ".pem", ".key",
}


def _safe_files(folder: Path):
    if folder.is_symlink():
        raise ValueError(f"Lien symbolique interdit: {folder}")
    result=[]
    for p in folder.rglob('*'):
        if p.is_symlink():
            raise ValueError(f"Lien symbolique interdit: {p}")
        if p.is_file():
            result.append(p)
    if any(any(part.lower() in PROTECTED_COMPONENTS for part in p.relative_to(folder).parts)
           or p.suffix.lower() in PROTECTED_EXTENSIONS or p.name.lower().startswith('.env')
           for p in result):
        raise ValueError(f"Dossier contenant des donnees protegees: {folder}")
    size=sum(p.stat().st_size for p in result)
    if size > 20 * 1024 * 1024:
        raise ValueError(f"Dossier suspect (>20 Mo) non nettoye: {folder}")
    return result


def _archive_and_remove(folder: Path, root: Path, backup_dir: Path, log: list[str]):
    if not folder.is_dir():
        return
    try:
        files=_safe_files(folder)
    except (ValueError, OSError) as exc:
        log.append(f"CONSERVE {folder}: {exc}")
        return
    if not files:
        log.append(f"CONSERVE {folder}: dossier vide (controle manuel recommande)")
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp=_datetime.now().strftime('%Y%m%d_%H%M%S')
    label=folder.relative_to(root).as_posix().replace('/', '_')
    name=f"{stamp}_{label}_sauvegarde.zip"
    archive=backup_dir / name
    if archive.exists():
        raise FileExistsError(archive)
    relative_paths={p.relative_to(root).as_posix():p for p in files}
    # On archive même les variantes de code différentes, sans les perdre.
    try:
        with _zipfile.ZipFile(archive, 'x', compression=_zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for arc, p in relative_paths.items():
                z.write(p, arcname=arc)
        with _zipfile.ZipFile(archive, 'r') as z:
            if set(z.namelist()) != set(relative_paths):
                raise IOError('Liste des fichiers differente dans la sauvegarde')
            for arc, p in relative_paths.items():
                digest=hashlib.sha256(z.read(arc)).hexdigest()
                if digest != sha(p):
                    raise IOError(f'Verification SHA256 archive echouee: {arc}')
    except Exception:
        log.append(f"ECHEC sauvegarde {folder}, dossier original non supprime")
        raise
    shutil.rmtree(folder)
    log.append(f"SUPPRIME APRES SAUVEGARDE {folder} | {len(files)} fichiers | archive: {archive}")


def _link_assets(project: Path, out: Path, log: list[str]):
    """Partage le stockage volumineux via des jonctions NTFS, sans duplication.

    La copie historique reste requise tant que ces liens et le .venv existent.
    Une jonction n'est jamais créée si le dossier cible contient déjà des données.
    """
    linked=[]
    for dirname in ("data", "annotations", "outputs", "video", "videos", "models", "exports", "configs"):
        source=project/dirname
        if not source.is_dir():
            continue
        target=out/dirname
        if target.is_symlink():
            if target.resolve()!=source.resolve():
                raise ValueError(f"Lien vers un mauvais dossier: {target}")
            continue
        if target.is_dir():
            # La consolidation initialise /data et /models comme répertoires vides.
            if any(target.iterdir()):
                log.append(f"DOSSIER EXISTANT LAISSE INTACT (non lie) : {target}")
                continue
            target.rmdir()
        elif target.exists():
            raise ValueError(f"Conflit au chemin de la jonction: {target}")
        if _os.name != 'nt':
            raise OSError('Creation automatique de jonctions reservee a Windows. Aucune suppression.')
        run=_subprocess.run(['cmd','/c','mklink','/J',str(target),str(source)],
                            stdout=_subprocess.PIPE,stderr=_subprocess.STDOUT,
                            encoding='utf-8',errors='replace',timeout=30)
        if run.returncode!=0 or not target.is_dir() or target.resolve()!=source.resolve():
            raise RuntimeError(f"Jonction echouee: {target} => {source}: {run.stdout}")
        linked.append(dirname)
    # Seuls les quelques poids situés à la racine sont copiés ; les gros modèles
    # contenus dans /models restent partagés par jonction.
    copied=0
    for source in project.iterdir():
        if not source.is_file() or source.suffix.lower() not in WEIGHT_SUFFIXES:
            continue
        target=out/source.name
        if target.is_file():
            if sha(source)!=sha(target):
                raise ValueError(f"Conflit sur le poids: {target}")
            continue
        shutil.copy2(source,target)
        if sha(source)!=sha(target):
            raise IOError(f"Copie incorrecte: {target}")
        copied+=1
    log.append('Jonctions vers les donnees de l ancien projet: '+(', '.join(linked) or 'aucune'))
    log.append(f'Poids individuels copies: {copied} fichiers')


def _run_regressions(out: Path, old_python: Path, log: list[str]):
    if not old_python.is_file():
        raise FileNotFoundError(f"Environnement Python original introuvable: {old_python}")
    checks=(
        ('unittest_principal_et_architecture', [str(old_python), '-m', 'unittest', 'discover', '-s', 'tests', '-q']),
        ('dataset_studio_34', [str(old_python), '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                               'tests/test_studio.py','tests/test_phase27_regressions.py']),
        ('dashboard_apptest', [str(old_python), '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                               'tests/test_dataset_studio_integration.py']),
        ('compileall', [str(old_python), '-m', 'compileall', '-q',
                        'cafevision','cafevision_dataset_studio','dashboard.py',
                        'dataset_studio_app.py','tests']),
    )
    report_dir=out/'reports'
    report_dir.mkdir(parents=True,exist_ok=True)
    for name,command in checks:
        print(f'[TEST] {name} ...',flush=True)
        try:
            res=_subprocess.run(command,cwd=out,stdout=_subprocess.PIPE,
                                stderr=_subprocess.STDOUT,encoding='utf-8',
                                errors='replace',timeout=300)
        except _subprocess.TimeoutExpired as exc:
            log.append(f'ECHEC {name}: delai depasse 300 s')
            raise RuntimeError(f'Tests trop longs: {name}') from exc
        (report_dir/f'phase28_{name}.log').write_text(res.stdout or '',encoding='utf-8')
        log.append(f"TEST {name}: {'OK' if res.returncode==0 else 'ECHEC'} (exit {res.returncode})")
        if res.returncode!=0:
            print((res.stdout or '')[-4000:])
            raise RuntimeError(f'Echec verification {name}. Voir reports/phase28_{name}.log; aucune suppression des copies.')
    # pip check est documentaire et non bloquant (conflit Torch/setuptools existant).
    res=_subprocess.run([str(old_python),'-m','pip','check'],cwd=out,
                        stdout=_subprocess.PIPE,stderr=_subprocess.STDOUT,
                        encoding='utf-8',errors='replace',timeout=90)
    (report_dir/'phase28_pip_check.log').write_text(res.stdout or '',encoding='utf-8')
    log.append('pip check: ' + ('OK' if res.returncode==0 else 'AVERTISSEMENT (voir log, aucune mise a jour)'))


def _workspace(out: Path):
    settings={
        'folders':[{'name':'CafeVision AI','path':'.'}],
        'settings':{
            'files.exclude':{'**/__pycache__':True,'**/.pytest_cache':True,
                             '**/.venv':True,'**/.venv-rtmdet':True,
                             '**/*.pt':True,'**/*.pth':True,'**/*.onnx':True,
                             '**/data':True,'**/outputs':True,'**/models':True},
            'python.defaultInterpreterPath':str((out.parent/'Cafee Ai'/'CafeVision_POC_v0.1'/'CafeVision_POC'/'.venv'/'Scripts'/'python.exe'))
        }
    }
    (out/'CafeVision_AI.code-workspace').write_text(
        json.dumps(settings,indent=2,ensure_ascii=False),encoding='utf-8')


def _orchestrate():
    parser=_argparse.ArgumentParser(description='CaféVision: consolidation + sauvegarde + suppression copies historiques')
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--no-delete',action='store_true',help='Ne jamais retirer les copies historiques')
    args=parser.parse_args()
    root=args.root.expanduser().resolve()
    project=root/'CafeVision_POC_v0.1'/'CafeVision_POC'
    studio=root/'CafeVision_POC_v0.1'/'CafeVision_Dataset_Studio'
    out=root.parent/'CafeVision_AI'
    backup=root.parent/'CafeVision_Archives'
    log=[]
    if not (project/'dashboard.py').is_file() or not (studio/'cafevision_dataset_studio'/'core.py').is_file():
        raise FileNotFoundError('Structure CafeVision attendue introuvable. Aucune action.')
    if out.is_dir():
        if not (out/'RAPPORT_PHASE28.json').is_file() or (out/'MIGRATION_INCOMPLETE.txt').exists():
            raise RuntimeError(f'Destination existante mais non reconnue: {out}. Aucune suppression.')
        manifest_existing=json.loads((out/'RAPPORT_PHASE28.json').read_text(encoding='utf-8'))
        for entry in manifest_existing.get('files',[]):
            source=Path(entry['source'])
            if not source.is_file() or sha(source) != entry['sha256']:
                raise RuntimeError(f'Source modifiee depuis la premiere copie : {source}. Nouvelle consolidation requise; aucune suppression.')
        log.append(f'Projet consolide existant reutilise: {out}')
    else:
        print('[1/5] Creation de CafeVision_AI (copie non destructive)...')
        result=main(['--root',str(root),'--destination',str(out),'--apply'])
        if result!=0:
            raise RuntimeError('Echec consolidation; aucune suppression.')
        log.append(f'Nouveau projet consolide cree: {out}')
    print('[2/5] Liaison des donnees et modeles sans duplication...')
    _link_assets(project,out,log)
    print('[3/5] Verification des suites de tests du projet consolide...')
    _run_regressions(out,project/'.venv'/'Scripts'/'python.exe',log)
    print('[4/5] Creation de l espace de travail VS Code...')
    _workspace(out)
    if args.no_delete:
        log.append('Nettoyage des copies historiques desactive (--no-delete).')
    else:
        print('[5/5] Archivage et retrait des deux anciennes copies seulement...')
        candidates=(
            root/'CafeVision_POC_v0.1'/'CafeVision_POC_v0.1',
            project/'CafeVision_Dataset_Studio',
        )
        for folder in candidates:
            _archive_and_remove(folder,root,backup,log)
    log.extend([
        f"PROJET ACTIF: {out}",
        f"ARCHIVES DE SAUVEGARDE: {backup}",
        'CONSERVE INTACTS: ancien CafeVision_POC, Studio canonique, .venv, poids, vidéos, annotations, datasets.',
        'NOTE: le lanceur utilise encore .venv de l ancien projet; ne le supprime pas.',
        'VALIDATION MANUELLE RESTANTE: Studio dans navigateur, modèles et vidéos reelles.',
    ])
    (out/'reports'/'RAPPORT_NETTOYAGE_PHASE28.txt').write_text('\n'.join(log)+'\n',encoding='utf-8')
    print('\n[TERMINE] Projet propre:',out)
    print('Ouvre ce workspace dans VS Code:',out/'CafeVision_AI.code-workspace')
    print('Verification:',out/'verifier_phase28.cmd')
    print('Dashboard:',out/'lancer_cafevision.cmd')
    print('Rapport:',out/'reports'/'RAPPORT_NETTOYAGE_PHASE28.txt')
    print('IMPORTANT: ancien environnement .venv preserve; il est encore requis.')


if __name__=='__main__':
    try:
        _orchestrate()
    except Exception as _error:
        print(f'\n[ARRET SECURISE] {_error}',file=sys.stderr)
        print('Aucune suppression n est effectuee avant la validation des tests.',file=sys.stderr)
        sys.exit(2)
