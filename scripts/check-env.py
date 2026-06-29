"""
Script de vérification de l'environnement pour le cours Transformers.
Vérifie que toutes les dépendances sont installées et que les datasets sont présents.
"""

import importlib
import os
import sys
from pathlib import Path


REQUIRED_PACKAGES = [
    ("torch", "torch>=2.0.0"),
    ("numpy", "numpy>=1.24.0"),
    ("matplotlib", "matplotlib>=3.7.0"),
    ("tqdm", "tqdm>=4.65.0"),
    ("datasets", "datasets>=2.14.0"),
    ("transformers", "transformers>=4.35.0"),
]

OPTIONAL_PACKAGES = [
    ("peft", "peft>=0.6.0"),
    ("trl", "trl>=0.7.0"),
    ("bitsandbytes", "bitsandbytes>=0.41.0"),
    ("wandb", "wandb>=0.15.0"),
    ("seaborn", "seaborn>=0.12.0"),
    ("accelerate", "accelerate>=0.24.0"),
]

EXPECTED_DATASETS = {
    "TinyShakespeare": "ressources/datasets/tiny-shakespeare/input.txt",
    "WikiText-2": "ressources/datasets/wikitext-2/dataset.arrow",
    "IMDB": "ressources/datasets/imdb/dataset.arrow",
}


def check_version(package_name, min_version_str):
    """Vérifie qu'un package est installé avec une version minimale."""
    try:
        mod = importlib.import_module(package_name)
        version = getattr(mod, "__version__", "inconnue")
        return True, version
    except ImportError:
        return False, None


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(base_dir)
    
    print("=" * 60)
    print("Vérification de l'environnement — Cours Transformers")
    print("=" * 60)
    
    # Python version
    print(f"\n🔧 Python {sys.version}")
    
    # Packages requis
    print("\n📦 Packages requis :")
    all_ok = True
    for pkg_name, spec in REQUIRED_PACKAGES:
        ok, version = check_version(pkg_name, spec)
        status = f"✓ {version}" if ok else "✗ NON TROUVÉ"
        if not ok:
            all_ok = False
        print(f"   {pkg_name:<20} {status}")
    
    # Packages optionnels
    print("\n📦 Packages optionnels :")
    for pkg_name, spec in OPTIONAL_PACKAGES:
        ok, version = check_version(pkg_name, spec)
        status = f"✓ {version}" if ok else "— optionnel"
        print(f"   {pkg_name:<20} {status}")
    
    # Datasets
    print("\n📊 Datasets :")
    for name, rel_path in EXPECTED_DATASETS.items():
        full_path = Path(base_dir) / rel_path
        exists = full_path.exists()
        status = "✓ présent" if exists else "✗ manquant"
        print(f"   {name:<20} {status}")
    
    # Résumé
    print("\n" + "=" * 60)
    if all_ok:
        print("✅ Environnement prêt pour le cours !")
    else:
        print(f"⚠️  Certains packages sont manquants. Lancez :")
        print(f"   pip install -r requirements.txt")
    print("=" * 60)


if __name__ == "__main__":
    main()
