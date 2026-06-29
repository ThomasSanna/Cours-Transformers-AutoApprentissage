// Cours Transformers — Séance 6 : Decoder-Only, Encoder-Only, T5
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#import "@preview/fletcher:0.5.5" as f: diagram, node, edge

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 6 : Decoder-Only, Encoder-Only, T5")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★], [*Prérequis :* S1-5])
#pagebreak()


#figure(
  image("figures/gpt-decoder_be950680.png", width: 80%),
  caption: [Architecture GPT — decoder-only avec masque causal],
)

= Les trois familles architecturales

Le Transformer original a trois descendants principaux :

#table(columns: (auto, auto, auto, auto),
  [*Famille*], [*Architecture*], [*Masque*], [*Exemples*],
  [Encoder-only], [Empilement d'encodeurs], [Bidirectionnel], [BERT, RoBERTa],
  [Decoder-only], [Empilement de décodeurs], [Causal], [GPT, Llama, Mistral],
  [Encoder-Decoder], [Encodeur + Décodeur], [Mixte], [T5, BART, original],
)

#figure(
  f.diagram(
    spacing: (3em, 1.8em),
    node-stroke: 0.6pt, node-fill: luma(240),
    f.node((-1,0), [GPT], fill: luma(200)),
    f.node((-1,1), [Embedding $+$ PE]),
    f.node((-1,2), [Décodeur $times N$]),
    f.node((-1,3), [Linéaire]),
    f.node((-1,4), [Sortie], fill: luma(200)),
    f.edge((-1,0),(-1,1)), f.edge((-1,1),(-1,2)),
    f.edge((-1,2),(-1,3)), f.edge((-1,3),(-1,4)),
    f.node((4,0), [BERT], fill: luma(200)),
    f.node((4,1), [Embedding $+$ PE]),
    f.node((4,2), [Encodeur $times N$]),
    f.node((4,3), [Linéaire]),
    f.node((4,4), [Sortie], fill: luma(200)),
    f.edge((4,0),(4,1)), f.edge((4,1),(4,2)),
    f.edge((4,2),(4,3)), f.edge((4,3),(4,4)),
    f.node((9,0), [T5], fill: luma(200)),
    f.node((9,1), [Encodeur $times N$]),
    f.node((9,2), [Décodeur $times N$]),
    f.node((9,3), [Linéaire]),
    f.node((9,4), [Sortie], fill: luma(200)),
    f.edge((9,0),(9,1)), f.edge((9,1),(9,2)),
    f.edge((9,2),(9,3)), f.edge((9,3),(9,4)),
  ),
  caption: [Comparaison GPT (decoder-only) / BERT (encoder-only) / T5 (encoder-decoder)],
)
#v(0.5em)

= Decoder-only (GPT)

== Architecture

Empilement de $L$ blocs décodeurs. Chaque bloc :
$ x' = x + "MHA"("RMSNorm"(x)) quad "avec masque causal" $
$ x'' = x' + "FFN"("RMSNorm"(x')) $

Pas d'encodeur, pas de cross-attention. Modèle purement autorégressif.

== Objectif d'entraînement

Maximiser la log-vraisemblance des tokens :

$ L = sum_(t=1)^T log P(x_t | x_(1:t-1) ; theta) $

C'est un objectif de *language modeling* standard.

== Évolution GPT

| Modèle | Date | Paramètres | Données | Spécificité |
|--------|------|------------|---------|-------------|
| GPT-1 | 2018 | 117M | BookCorpus | Premier decoder-only |
| GPT-2 | 2019 | 1.5B | WebText | Zero-shot, Pre-LN |
| GPT-3 | 2020 | 175B | CommonCrawl | In-context learning |
| GPT-4 | 2023 | ~1.8T (estimé) | Massif | Multimodal |

== In-Context Learning (ICL)

Propriété émergente des grands decoder-only : capacité à résoudre des tâches sans fine-tuning, uniquement par des exemples dans le prompt.

*Few-shot :* quelques exemples dans le prompt.
*Zero-shot :* description de la tâche uniquement.

infobox[
  L'ICL est une propriété *émergente* qui apparaît à partir d'une certaine échelle (> 10B paramètres environ).
  C'est la raison principale pour laquelle les decoder-only dominent aujourd'hui.
]


#figure(
  image("figures/bert-encoder_b311d424.png", width: 80%),
  caption: [Architecture BERT — encoder-only bidirectionnel],
)

= Encoder-only (BERT)

== Architecture

Empilement de $L$ blocs encodeurs (attention *bidirectionnelle* — pas de masque causal).

== Pré-entraînement : Masked LM

On masque aléatoirement 15% des tokens et on demande au modèle de les prédire :

$ L_"MLM" = sum_(i in M) log P(x_i | x_(\M)) $

où $M$ est l'ensemble des positions masquées.

Stratégie de masking (pour 15% des tokens) :
- 80% : remplacer par `[MASK]`
- 10% : remplacer par un token aléatoire
- 10% : laisser inchangé

*Pourquoi cette stratégie ?* Éviter un décalage entre pré-entraînement (où `[MASK]` apparaît) et fine-tuning (où il n'apparaît pas).

== Next Sentence Prediction (NSP)

$ L_"NSP" = -[y log P("IsNext") + (1-y) log P("NotNext")] $

*Problème :* RoBERTa (Liu et al., 2019) montre que NSP n'est pas utile. Le MLM seul suffit.

== Fine-tuning BERT

On remplace la tête de MLM par une tête spécifique à la tâche :
- Classification : token `[CLS]` + couche linéaire
- QA : prédire le début et la fin de la réponse
- NER : classifier chaque token

infobox[
  BERT est *bidirectionnel* → meilleure compréhension, mais ne peut pas générer.
  GPT est *unidirectionnel* → peut générer, mais compréhension moins riche.
  Ce compromis est aujourd'hui remis en question par les modèles modernes.
]


#figure(
  image("figures/gpt-decoder_3c701ea4.png", width: 80%),
  caption: [Architecture T5 — encodeur-décodeur],
)

= Encoder-Decoder (T5)

== Text-to-Text

T5 (Raffel et al., 2019) unifie toutes les tâches NLP sous le même format : *texte vers texte*.

$ "input:" "translate English to German: ..." -> "output:" "..." $

== Span Corruption

Plutôt que MLM, T5 corrompt des *spans* (segments) de texte :

Original : "The cat sits on the mat."
Corrompu : "The `[X]` sits `[Y]` the mat."
Cible : "`[X]` cat `[Y]` on `[Z]`."

== Architecture

T5 suit le Transformer original (encodeur-décodeur) avec des modifications mineures :
- Positional encoding relatif (T5 bias)
- LayerNorm avant les sous-couches (Pre-LN)
- Activation ReLU dans le FFN (pas GELU)

= Comparaison et tendances

#table(columns: (auto, auto, auto, auto),
  [*Critère*], [*GPT (decoder)*], [*BERT (encoder)*], [*T5 (enc-dec)*],
  [Compréhension], [Bonne], [Excellente], [Excellente],
  [Génération], [Excellente], [✗ impossible], [Excellente],
  [Scaling], [Excellente], [Bonne], [Modéré (2× params)],
  [ICL], [Oui], [Non], [Limité],
  [Inférence], [Rapide], [Très rapide], [2× plus lent],
)

infobox[
  *Pourquoi le decoder-only a gagné :*
  1. Simplicité architecturale (un seul stack)
  2. Scaling efficace (pas de compute gaspillé sur l'encodeur)
  3. ICL émergent à grande échelle
  4. Flexibilité (toute tâche = texte)
]

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Comparaison des masques

Soit une phrase de 4 tokens avec $d = 4$. Pour chaque architecture :
1. GPT (causal) : écrivez la matrice d'attention (quels tokens peuvent attendre quels tokens)
2. BERT (bidirectionnel) : même question
3. Combien de paires (query, key) pour chaque ?

== Exercice 2 : MLM

Phrase : "Le chat [MASK] sur le tapis."
Vocabulaire : [chat, dort, court, sur, tapis, le, maison]
1. Quels tokens le modèle peut-il utiliser pour prédire [MASK] ?
2. Pourquoi BERT est meilleur que GPT pour cette tâche ?

== Exercice 3 : Fine-tuning BERT

Chargez `bert-base-uncased` avec HuggingFace et fine-tunez-le sur IMDB.
Comparez la performance avec un classifieur linéaire simple sur les embeddings.
