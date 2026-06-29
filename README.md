# Cours Transformers — Master IA

Cours complet et exigeant sur les Transformers : mathématiques fondamentales, architectures, applications modernes (MoE, etc.), avec QCM, exercices sur vrais datasets, et implémentation from scratch.

## Public visé

Master IA — prérequis : Deep Learning (backprop, CNN), algèbre linéaire, probabilités (softmax, cross-entropy), Python/PyTorch.

## Volume horaire

16 séances × 3h = 48h (≈ 1h30 cours + 1h30 TP par séance)

## Programme

### Bloc I — Fondations (Séances 1–4)
| Séance | Sujet | TP |
|--------|-------|-----|
| 1 | Des RNNs à l'Attention | Limites des RNNs |
| 2 | Architecture Transformer originale | Attention from scratch |
| 3 | Positional Encoding & Décodage | Positional Encoding + décodage |
| 4 | Entraînement des Transformers | Entraînement d'un petit Transformer |

### Bloc Maths (Séance 5)
| Séance | Sujet | Exercices |
|--------|-------|-----------|
| 5 | Mathématiques fondamentales (backprop attention, gradients, initialisation) | Exercices papier + Python |

### Bloc II — Architectures modernes (Séances 6–9)
| Séance | Sujet | TP |
|--------|-------|-----|
| 6 | Decoder-only (GPT), Encoder-only (BERT), T5 | Fine-tuning BERT |
| 7 | Positional Encodings avancés (RoPE, ALiBi, T5 bias) | RoPE/ALiBi from scratch |
| 8 | Normalization & Architecture Variants | Comparaison normalisations |
| 9 | **GPT-2 from scratch (100% TP)** | Implémentation complète |

### Bloc III — Efficacité & Scaling (Séances 10–12)
| Séance | Sujet | TP |
|--------|-------|-----|
| 10 | Attention efficace (FlashAttention, GQA, MQA, MLA) | FlashAttention concept |
| 11 | Mixture of Experts (MoE) | MoE from scratch |
| 12 | Scaling Laws (Kaplan, Chinchilla, Data-Constrained) | Expériences de scaling |

### Bloc IV — Mise en pratique & Alignment (Séances 13–15)
| Séance | Sujet | TP |
|--------|-------|-----|
| 13 | Fine-tuning efficace (LoRA, PEFT) | LoRA fine-tuning |
| 14 | **Instruction tuning (100% TP)** | Fine-tuning d'un LLM |
| 15 | Alignment (RLHF, DPO) | DPO alignment |

### Bloc V — Projet (Séance 16)
| Séance | Sujet |
|--------|-------|
| 16 | Soutenances & Synthèse |

## Structure des dossiers

```
cours-transformers/
├── cours/           # Supports de cours (Typst → PDF)
├── tp/              # Travaux pratiques (Python/Jupyter)
├── qcm/             # QCM (YAML)
├── exos/            # Exercices papier + code
├── projets/         # Sujets et ressources projet
├── ressources/      # Papiers, démos, datasets
├── evaluations/     # Contrôles
├── app/             # Application de révision (dashboard + QCM)
└── scripts/         # Utilitaires
```

## Application de révision

Une application web SPA pour réviser le cours, suivre sa progression et tester ses connaissances avec les QCM interactifs.

### Fonctionnalités

- **Tableau de bord** — vue d'ensemble des 16 séances groupées par blocs, avec barre de progression globale
- **Détail séance** — accès rapide au PDF du cours, au TP Jupyter, aux exercices et au QCM associé
- **QCM interactif** — navigation question par question, badge de difficulté, corrigé détaillé avec explications
- **Suivi de progression** — chaque ressource (PDF, TP, QCM) peut être marquée comme faite ; la progression est sauvegardée dans le navigateur

### Lancement

```bash
cd cours-transformers
python -m http.server 8000
```

Ouvrir [http://localhost:8000/app/](http://localhost:8000/app/)

### Structure

| Fichier | Rôle |
|---------|------|
| `index.html` | Point d'entrée de l'application |
| `style.css` | Thème sombre, responsive |
| `app.js` | Moteur SPA : routage, QCM, progression localStorage |
| `data.json` | Données pré-compilées (16 séances, 70 questions QCM) |
| `build-data.py` | Génère `data.json` à partir des YAML du dossier `qcm/` |

### Re-générer les données

```bash
python app/build-data.py
```

Nécessaire si les QCM sont modifiés.

## Dépendances

### Installation Conda

La voie recommandée est d'utiliser le fichier [environment.yml](environment.yml) :

```bash
conda env create -f environment.yml
conda activate cours-transformers
```

## Utilisation

1. **Télécharger les datasets** : `python scripts/download-datasets.py`
2. **Vérifier l'environnement** : `python scripts/check-env.py`
3. **Compiler les cours** : `typst compile cours/01-introduction/main.typ`
4. **Lancer les TPs** : `jupyter notebook tp/01-rnn-limits/tp01.ipynb`

## Références principales

- Vaswani et al., "Attention Is All You Need" (2017)
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers" (2019)
- Radford et al., "GPT-2: Language Models are Unsupervised Multitask Learners" (2019)
- Hoffmann et al., "Training Compute-Optimal Large Language Models" (2022)
- Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention" (2022)
- Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models" (2022)
- Rafailov et al., "Direct Preference Optimization" (2023)
