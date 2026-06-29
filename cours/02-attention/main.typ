// Cours Transformers — Séance 2 : L'Architecture Transformer Originale
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#let defn(body) = hb([*Définition.* #body])
#import "@preview/fletcher:0.5.5" as f: diagram, node, edge

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 2 : L'Architecture Transformer Originale")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")
]

#v(1em)

#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★], [*Prérequis :* Séance 1])

#grid(columns: (1fr, 1fr),
  [*Objectifs :* Comprendre chaque bloc du Transformer : attention, multi-têtes, FFN, résidus],
  [*Mots-clés :* QKV, multi-head attention, causal mask, layer norm, skip connection])

#pagebreak()

= Introduction

Le papier "Attention Is All You Need" (Vaswani et al., 2017) propose une architecture qui *supprime toute récurrence*. Le modèle traite toutes les positions d'une séquence en parallèle, en utilisant l'attention comme seul mécanisme de mixing entre tokens.

C'est l'architecture fondatrice de tous les LLMs modernes.

#pagebreak()


#figure(
  image("figures/transformer-arch_8b966465.png", width: 80%),
  caption: [Architecture complète du Transformer original (Vaswani et al., 2017)],
)

= Vue d'ensemble architecturale

Le Transformer original suit une architecture *encodeur-décodeur* :

- *Encodeur :* $N = 6$ couches identiques. Chaque couche : Multi-Head Attention + Add&Norm + FFN + Add&Norm
- *Décodeur :* $N = 6$ couches identiques. Chaque couche : Masked MHA + Add&Norm + Cross-Attention + Add&Norm + FFN + Add&Norm

#figure(
  rect(fill: luma(235), width: 100%, height: 200pt, align(center + horizon, text(size: 10pt, luma(100), "[Schéma : Architecture complète du Transformer — encodeur à gauche, décodeur à droite]"))),
  caption: "Architecture Transformer (Vaswani et al., 2017)",
)

*Dimensions :*
- $d_"model" = 512$ (dimension des représentations)
- $h = 8$ têtes d'attention
- $d_k = d_v = d_"model" / h = 64$
- $d_"ff" = 2048$ (dimension de la couche FFN intérieure)
- $N = 6$ couches

infobox[
  Ces dimensions sont celles du modèle "base". Tous les modèles modernes en dérivent avec des facteurs d'échelle différents.
]

#figure(
  f.diagram(
    spacing: (2.2em, 1.6em),
    node-stroke: 0.8pt,
    node-fill: luma(240),
    f.node((0, 3), [Q]),
    f.node((2, 3), [K]),
    f.node((4, 3), [V]),
    f.node((2, 1.5), [MatMul]),
    f.node((2, 0), [Scale $div sqrt(d_k)$]),
    f.node((2, -1.5), [Softmax]),
    f.node((2, -3), [MatMul]),
    f.node((2, -4.5), [Output]),
    f.edge((0,3), (2,1.5)), f.edge((2,3), (2,1.5)),
    f.edge((4,3), (4,-1.5)), f.edge((4,-1.5), (2,-3)),
    f.edge((2,1.5), (2,0)), f.edge((2,0), (2,-1.5)),
    f.edge((2,-1.5), (2,-3)), f.edge((2,-3), (2,-4.5)),
  ),
  caption: [Schéma de l'attention scalée — de Q, K, V vers la sortie],
)
#v(0.5em)


#figure(
  image("figures/transformer-arch_fb067d3d.png", width: 80%),
  caption: [Schéma du Scaled Dot-Product Attention — Q, K, V],
)

= Scaled Dot-Product Attention

== Définition

L'opération centrale du Transformer est l'*attention par produit scalaire pondéré* :

$
"Attention"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k)) V
$

où $Q, K, V$ sont respectivement les *queries*, *keys* et *values*.

== Pourquoi $1/sqrt(d_k)$ ?

Le produit scalaire entre deux vecteurs aléatoires indépendants de dimension $d_k$ a :
- Espérance : $0$
- Variance : $d_k$

Sans scaling, quand $d_k$ est grand, les scores d'attention deviennent très grands en magnitude, poussant le softmax dans des régions où le gradient est très faible (saturation).

#pagebreak()

== Forme matricielle

En pratique, on calcule l'attention pour toute la séquence en une opération matricielle :

Soit $X in RR^(n times d_"model")$ la séquence d'entrée de $n$ tokens.

$
Q &= X W^Q & K &= X W^K & V &= X W^V
$

où $W^Q, W^K, W^V in RR^(d_"model" times d_k)$.

$
"Attention"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k)) V
$

Résultat : $n times d_v$ (pour chaque token, une combinaison pondérée des valeurs de tous les tokens).

== Masques d'attention

*Causal mask (décodeur) :* empêche le modèle de voir les tokens futurs.

$ M_(i j) = cases(0 "si" i >= j, -oo "si" i < j) $

$ "Attention masquée"(Q, K, V) = "softmax"((Q K^T) / sqrt(d_k) + M) V $

*Padding mask :* ignore les tokens de padding dans les calculs.

infobox[
  Le causal mask est *triangulaire inférieur* : chaque token ne peut attendre que lui-même et les tokens précédents.
]


#figure(
  image("figures/multi-head-attention_c6cbbd81.png", width: 80%),
  caption: [Multi-Head Attention — plusieurs têtes d'attention en parallèle],
)

= Multi-Head Attention

== Motivation

Une seule tête d'attention ne peut apprendre qu'un seul type de relation entre les tokens. En utilisant *plusieurs têtes* en parallèle, le modèle peut capturer différents types de relations (syntaxiques, sémantiques, positional, etc.).

== Définition

$
"MultiHead"(Q, K, V) &= "Concat"("head"_1, ..., "head"_h) W^O \
"head"_i &= "Attention"(Q W_i^Q, K W_i^K, V W_i^V)
$

où $W_i^Q, W_i^K, W_i^V in RR^(d_"model" times d_k)$ et $W^O in RR^(h d_v times d_"model")$.

== Dimensions

Pour chaque tête $i$ :
- $Q_i = X W_i^Q$ : $(n times d_k)$
- $K_i = X W_i^K$ : $(n times d_k)$
- $V_i = X W_i^V$ : $(n times d_v)$
- Attention : $(n times d_v)$

Concaténation : $(n times h d_v) = (n times d_"model")$ (car $h d_v = d_"model"$).

Projection $W^O$ : $(n times d_"model")$.

== Interprétation

Chaque tête apprend une *projection différente* de l'espace d'entrée, lui permettant de se spécialiser sur différents aspects :

- Têtes syntaxiques (dépendances, coréférences)
- Têtes positionnelles (distance entre tokens)
- Têtes sémantiques (similarité de sens)

infobox[
  $d_k = d_v = d_"model" / h$. Le coût total de MHA est identique à une seule tête de dimension $d_"model"$.
  La différence : chaque tête opère dans un sous-espace de dimension réduite, forçant des spécialisations différentes.
]

= Position-Wise Feed-Forward Network

== Définition

Chaque couche du Transformer contient un FFN qui s'applique *indépendamment* à chaque position :

$
"FFN"(x) = "ReLU"(x W_1 + b_1) W_2 + b_2
$

où $W_1 in RR^(d_"model" times d_"ff")$, $W_2 in RR^(d_"ff" times d_"model")$.

== Rôle

Le FFN transforme les représentations *token par token*, après que l'attention les a mélangées *entre tokens*. C'est l'étape de *traitement* (vs l'attention qui est l'étape de *communication*).

== Variante moderne : SwiGLU

Les modèles modernes (Llama, Mistral, DeepSeek) remplacent ReLU par SwiGLU :

$
"FFN"_"SwiGLU"(x) = (x sigma(x) ⊙ (x W_1)) W_2 #h(0.5em) "où" sigma(x) = x / (1 + e^(-x))
$

où $W_"gate"$ est une troisième matrice de projection et $"SiLU"(x) = x dot sigma(x)$.

= Skip Connections et Layer Normalization

== Skip (Residual) Connections

Chaque sous-couche est entourée d'une connexion résiduelle :

$ x' = x + "Sublayer"(x) $

*Pourquoi :* le gradient peut circuler directement à travers la connexion résiduelle, évitant l'écrasement dans les couches profondes.

== Layer Normalization (Post-LN — version originale)

"
$ "LayerNorm"(x) = gamma ⊙ frac(x - mu, sqrt(sigma^2 + epsilon)) + beta $

où $mu = frac(1, d) sum_(i=1)^d x_i$, $sigma^2 = frac(1, d) sum_(i=1)^d (x_i - mu)^2$.

Le Transformer original utilise *Post-LN* : $x' = "LayerNorm"(x + "Sublayer"(x))$.

#pagebreak()

== Architecture complète d'un bloc encodeur

$
x_1 &= "LayerNorm"(x + "MHA"(x)) &" (Post-LN)" \
x_2 &= "LayerNorm"(x_1 + "FFN"(x_1))
$

= Résumé

*Points clés :*

1. Le Transformer utilise l'*attention* seule (pas de récurrence)
2. *Multi-Head Attention* : $h$ têtes en parallèle, chacune spécialisée
3. *FFN* : transformation par token
4. *Skip connections* : stabilisent le gradient
5. *LayerNorm* : normalise les activations
6. Parallélisation *complète* sur la dimension séquentielle

#align(right)[
  *Lecture obligatoire :* \
  Vaswani et al., "Attention Is All You Need" (2017) \
  *Complément :* Harvard NLP, "The Annotated Transformer"
]

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Dimensions

Soit un Transformer avec les paramètres suivants :
- $d_"model" = 256$, $h = 8$, $d_"ff" = 1024$, $N = 6$
- Séquence de $n = 32$ tokens, batch $b = 4$

1. Dimension de $Q$ pour une tête ?
2. Dimension de la matrice d'attention $Q K^T$ ?
3. Nombre total de paramètres de $W^O$ ?
4. Nombre de paramètres d'un bloc FFN ?

== Exercice 2 : Causal mask

Soit $Q = [[1, 0], [2, 1], [0, 2]]$ (3 tokens) et $K = Q$.

1. Calculez $S = Q K^T / sqrt(2)$
2. Appliquez le causal mask $M$
3. Calculez softmax ligne par ligne
4. Que devient l'attention pour le token 1 ? (indice : il ne voit que lui-même)
