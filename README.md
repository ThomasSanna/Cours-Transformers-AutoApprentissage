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
└── scripts/         # Utilitaires
```

## Dépendances

### Installation Conda avec CUDA

Pour un environnement GPU NVIDIA, une installation Conda simple et robuste est la suivante :

```bash
conda create -n cours-transformers python=3.11 -y
conda activate cours-transformers
conda install pytorch pytorch-cuda=12.1 -c pytorch -c nvidia -y
pip install -r requirements.txt --no-deps
```

Si vous n'avez pas de GPU compatible, remplacez la ligne PyTorch/CUDA par :

```bash
conda install pytorch cpuonly -c pytorch -y
```

Puis installez le reste des dépendances Python avec :

```bash
pip install -r requirements.txt --no-deps
```

Si vous préférez une installation purement pip, vous pouvez aussi utiliser :

```bash
pip install -r requirements.txt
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
