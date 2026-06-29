// Cours Transformers — Séance 16 : Projet Final
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#align(center)[#text(size: 24pt, weight: "bold", "S16 : Projet Final") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 6h], [*Difficulté :* ★★★★★], [*Prérequis :* S1-15])
#pagebreak()


#figure(
  image("figures/training-pipeline_c8a5ddc4.png", width: 80%),
  caption: [Pipeline d'entraînement d'un Transformer],
)

= Objectif

Concevoir, entraîner et évaluer un modèle Transformer sur un cas réel.

Le projet est libre — chaque équipe (2-3 étudiants) choisit parmi les pistes ci-dessous.

= Pistes


#figure(
  image("figures/gpt2-arch_6e70940c.png", width: 80%),
  caption: [Architecture GPT-2 — modèle decoder-only],
)

== Piste 1 : GPT-2 from scratch + Fine-tuning

1. Implémentez GPT-2 (125M) from scratch (PyTorch, sans HF Transformers)
2. Pré-entraînez sur OpenWebText (ou The Pile) — assez pour converger
3. Fine-tunez sur un dataset de chat (Alpaca, OpenAssistant) avec LoRA
4. Évaluez qualitativement les réponses générées
5. *Extension :* ajoutez RoPE, GQA, FlashAttention

*Livrables :*
- Notebook ou module Python complet
- Checkpoint du modèle pré-entraîné
- Échantillons de génération avant/après fine-tuning

== Piste 2 : Implémentation d'un papier récent

Choisissez un papier 2023-2025 et implémentez-le :

- *Mamba (Gu & Dao, 2024)* : SSM pour remplacer l'attention
- *DeepSeek V2 MLA* : attention latente multi-tête
- *Qwen2 MoE* : Mixture of Experts
- *RWKV* : RNN-like Transformer

*Livrables :*
- Implémentation reproductible
- Validation sur un benchmark (perplexité, classification)
- Analyse ABLATION (quelle contribution apporte chaque composant ?)

== Piste 3 : Analyse des mécanismes internes

Utilisez des outils d'interprétabilité pour comprendre un Transformer pré-entraîné :

- Activation patching sur GPT-2 Small
- Recherche de circuits (circuits features)
- Analyse des têtes d'attention (head importance, head patterns)
- Logit lens pour comprendre les prédictions

*Livrables :*
- Notebook d'analyse interactif
- Visualisations des mécanismes découverts
- Rapport expliquant les findings

== Piste 4 : Application à un domaine spécifique

- *Bioinformatique :* fine-tunez un petit modèle sur des séquences ADN/protéines
- *Code :* entraînez un modèle de complétion de code (Python/Java)
- *Audio :* adaptez un Transformer à de l'audio (AST)
- *Vision :* ViT sur un dataset de classification d'images

*Livrables :*
- Dataset préparé (publique)
- Modèle fine-tuné
- Benchmark sur la tâche cible

= Évaluation

| Critère | Poids |
|---------|-------|
| Code (qualité, reproductibilité) | 25% |
| Résultats expérimentaux | 30% |
| Analyse et ablation | 25% |
| Rapport (4 pages max) | 20% |

= Calendrier

| Semaine | Étape |
|---------|-------|
| 1 | Choix du sujet, préparation de l'environnement |
| 2 | Implémentation baseline |
| 3 | Expériences et ablation |
| 4 | Rapport final et soutenance |

= Ressources

- Compute : Google Colab (T4/P100) ou cluster universitaire
- Data : HuggingFace Datasets
- Code baseline : nanoGPT (Karpathy)
