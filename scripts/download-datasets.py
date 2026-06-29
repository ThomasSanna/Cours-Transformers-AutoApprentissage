"""
Script de téléchargement des datasets pour le cours Transformers.
Usage : python scripts/download-datasets.py [--small]
"""

import argparse
import os
import sys


def download_tiny_shakespeare(base_dir):
    """Télécharge TinyShakespeare pour les TPs de génération."""
    import urllib.request
    
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    save_dir = os.path.join(base_dir, "ressources", "datasets", "tiny-shakespeare")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "input.txt")
    
    if not os.path.exists(save_path):
        print("Téléchargement de TinyShakespeare...")
        urllib.request.urlretrieve(url, save_path)
        print(f"  ✓ Sauvegardé dans {save_path}")
    else:
        print(f"  ✓ TinyShakespeare déjà présent")


def download_wikitext(base_dir, small=True):
    """Télécharge WikiText via HuggingFace Datasets."""
    from datasets import load_dataset
    
    subset = "wikitext-2-raw-v1" if small else "wikitext-103-raw-v1"
    name = "WikiText-2" if small else "WikiText-103"
    save_dir = os.path.join(base_dir, "ressources", "datasets", "wikitext-2" if small else "wikitext-103")
    
    if not os.path.exists(os.path.join(save_dir, "dataset.arrow")):
        print(f"Téléchargement de {name}...")
        dataset = load_dataset("Salesforce/" + subset)
        dataset.save_to_disk(save_dir)
        print(f"  ✓ {len(dataset['train'])} exemples d'entraînement")
    else:
        print(f"  ✓ {name} déjà présent")


def download_imdb(base_dir):
    """Télécharge IMDB reviews via HuggingFace Datasets."""
    from datasets import load_dataset
    
    save_dir = os.path.join(base_dir, "ressources", "datasets", "imdb")
    
    if not os.path.exists(os.path.join(save_dir, "dataset.arrow")):
        print("Téléchargement de IMDB...")
        dataset = load_dataset("imdb")
        dataset.save_to_disk(save_dir)
        print(f"  ✓ {len(dataset['train'])} exemples d'entraînement")
    else:
        print("  ✓ IMDB déjà présent")


def download_fineweb_sample(base_dir):
    """Télécharge un échantillon FineWeb (10BT) via HuggingFace."""
    from datasets import load_dataset
    
    save_dir = os.path.join(base_dir, "ressources", "datasets", "fineweb-sample")
    
    if not os.path.exists(os.path.join(save_dir, "dataset.arrow")):
        print("Téléchargement de FineWeb sample-10BT...")
        dataset = load_dataset("HuggingFaceFW/fineweb", "sample-10BT", split="train")
        dataset.save_to_disk(save_dir)
        print(f"  ✓ {len(dataset)} exemples")
    else:
        print("  ✓ FineWeb déjà présent")


def download_cifar10(base_dir):
    """Télécharge CIFAR-10 via torchvision."""
    import torchvision
    
    save_dir = os.path.join(base_dir, "ressources", "datasets", "cifar10")
    os.makedirs(save_dir, exist_ok=True)
    
    if not os.path.exists(os.path.join(save_dir, "cifar-10-batches-py")):
        print("Téléchargement de CIFAR-10...")
        trainset = torchvision.datasets.CIFAR10(root=save_dir, train=True, download=True)
        testset = torchvision.datasets.CIFAR10(root=save_dir, train=False, download=True)
        print(f"  ✓ {len(trainset)} entraînement, {len(testset)} test")
    else:
        print("  ✓ CIFAR-10 déjà présent")


def main():
    parser = argparse.ArgumentParser(description="Téléchargement des datasets")
    parser.add_argument("--small", action="store_true", help="Téléchargement réduit")
    args = parser.parse_args()
    
    # Le script doit être exécuté depuis la racine du cours
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.chdir(base_dir)
    print(f"Répertoire racine : {base_dir}")
    
    print("\n=== Téléchargement des datasets ===\n")
    
    download_tiny_shakespeare(base_dir)
    download_wikitext(base_dir, small=True)
    download_imdb(base_dir)
    
    if not args.small:
        download_cifar10(base_dir)
        download_fineweb_sample(base_dir)
    
    print("\n=== Téléchargement terminé ===")


if __name__ == "__main__":
    main()
