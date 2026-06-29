// Cours Transformers — Séance 3 : Positional Encoding & Décodage
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#import "@preview/fletcher:0.5.5" as f: diagram, node, edge

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 3 : Positional Encoding & Décodage")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")
]

#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★], [*Prérequis :* Séances 1-2])

#pagebreak()

#figure(
  f.diagram(
    spacing: (2em, 1.5em),
    node-stroke: 0.6pt, node-fill: luma(240),
    f.node((0,0), [Entrée], fill: luma(200)),
    f.node((0,1), [Embedding $+$ PE]),
    f.node((0,2), [Encodeur $times N$], fill: luma(210)),
    f.node((0,3), [Décodeur $times N$], fill: luma(210)),
    f.node((0,4), [Linéaire + Softmax]),
    f.node((0,5), [Sortie], fill: luma(200)),
    f.edge((0,0),(0,1)), f.edge((0,1),(0,2)),
    f.edge((0,2),(0,3)), f.edge((0,3),(0,4)), f.edge((0,4),(0,5)),
    f.node((4,0), [Sorties décalées], fill: luma(200)),
    f.node((4,1), [Embedding $+$ PE]),
    f.node((4,2), [Décodeur $times N$], fill: luma(210)),
    f.node((4,3), [Linéaire + Softmax]),
    f.node((4,4), [Sortie], fill: luma(200)),
    f.edge((4,0),(4,1)), f.edge((4,1),(4,2)),
    f.edge((4,2),(4,3)), f.edge((4,3),(4,4)),
    f.edge((0,2),(4,2), label: [Cross-Attention], bend: -30deg),
  ),
  caption: [Architecture encodeur-décodeur du Transformer original],
)
#v(0.5em)


#figure(
  image("figures/positional-encoding_88efd9b3.png", width: 80%),
  caption: [Positional Encoding — injection de l'information de position],
)

= Pourquoi un Positional Encoding ?

Le Transformer traite tous les tokens en parallèle. Contrairement à un RNN, il n'a _aucune notion d'ordre_ : permuter deux tokens d'entrée ne change pas la sortie.

*Problème :* "Le chat mange la souris" $!=$ "La souris mange le chat".

Il faut _injecter_ l'information de position dans le modèle.

infobox[
  Le Positional Encoding est la seule source d'information temporelle dans le Transformer.
  Sans lui, le modèle voit un *sac de mots*.
]

= Positional Encoding sinusoïdal

== Formule

Vaswani et al. proposent un encodage déterministe basé sur des sinusoïdes :

Pour une position $p$ et une dimension $i$ (avec $0 <= i < d/2$) :

$
"PE"(p, 2i) &= sin(p / 10000^(2i / d)) \
"PE"(p, 2i + 1) &= cos(p / 10000^(2i / d))
$

où $d = d_"model" = 512$ dans l'article original.


#figure(
  image("figures/sinusoidal-waves_05b74532.png", width: 80%),
  caption: [Visualisation des ondes sinusoïdales du Positional Encoding],
)

== Visualisation

Chaque paire de dimensions $(2i, 2i+1)$ code une sinusoïde de fréquence $f_i = 10000^(-2i/d)$ :
- $i$ petit : fréquences _élevées_ → motifs locaux, positions proches
- $i$ grand : fréquences _basses_ → motifs globaux, positions lointaines

infobox[
  Les hautes fréquences capturent les relations de *voisinage*.
  Les basses fréquences capturent les relations *globales*.
]

== Propriété de translation

$"PE"(p+k, 2i)$ est une _transformation linéaire_ de $"PE"(p, 2i)$ :

$
"PE"(p+k, 2i) &= sin((p+k) omega_i) \
&= sin(p omega_i) cos(k omega_i) + cos(p omega_i) sin(k omega_i) \
&= "PE"(p, 2i) cos(k omega_i) + "PE"(p, 2i+1) sin(k omega_i)
$

où $omega_i = 10000^(-2i / d)$. C'est une _rotation_ dans le plan $(2i, 2i+1)$ d'angle $k omega_i$.

infobox[
  *Conséquence :* l'attention entre deux tokens à distance $k$ ne dépend que de $k$, pas des positions absolues $p_1$, $p_2$.
]

== Sinusoïdal vs appris

Le papier compare aussi un PE appris (embedding entraînable). Résultat : quasi-identique. Le sinusoïdal est choisi car :
- Zéro paramètre appris
- Généralise potentiellement à des séquences plus longues
- Structure multi-échelle utile


#figure(
  image("figures/positional-encoding_4c55766c.png", width: 80%),
  caption: [Principe du décodage pas-à-pas dans le Transformer],
)

= Décodage auto-régressif

== Principe

$
P(y_1, ..., y_n | x) = product_(t=1)^n P(y_t | y_(t-1), ..., y_1, x)
$

À chaque pas $t$, le modèle prédit la distribution sur le vocabulaire pour $y_t$, conditionné par tous les tokens précédents.

== Teacher Forcing

Pendant l'entraînement : on injecte le _vrai_ token $y_(t-1)$ (pas la prédiction du modèle).

*Avantage :* parallélisation complète (toute la séquence est connue d'avance).
*Inconvénient :* _exposure bias_ — à l'inférence, le modèle doit s'appuyer sur ses propres prédictions.

== Boucle d'inférence

1. Token initial `<BOS>`
2. Pour $t = 1$ à $T_"max"$ :
   a. Forward pass du décodeur
   b. Lire $P(y_t | y_(< t), x)$
   c. Échantillonner $hat(y)_t$
   d. Stop si `<EOS>` ou $t = T_"max"$
3. Retourner la séquence

= Stratégies de génération

== Greedy

$ hat(y)_t = "argmax"_y P(y | y_(< t), x) $

*Problème :* pas de retour en arrière possible.

== Beam Search

Garder $k$ meilleures hypothèses. À chaque pas : $k^2$ candidats → top $k$.

== Température

$ P_T(y) = "softmax"("logits" / T) $

- $T -> 0$ : déterministe (greedy)
- $T = 1$ : standard
- $T > 1$ : plus de diversité

== Top-k et Top-p

*Top-k :* ne considérer que les $k$ tokens les plus probables.
*Top-p (nucleus) :* tokens dont la proba cumulée atteint $p$.

= Résumé

1. Le Positional Encoding sinusoïdal injecte l'ordre dans le modèle
2. Les fréquences multiples couvrent relations locales et globales
3. La propriété de translation ($"PE"(p+k)$ est rotation de $"PE"(p)$)
4. Le décodage auto-régressif génère séquentiellement
5. Température, top-k, top-p contrôlent la diversité

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Visualisation du PE

Pour $d = 6$ :
1. Calculez $"PE"(0, i)$ et $"PE"(5, i)$ pour $i = 0, 2, 4$
2. Vérifiez la propriété de rotation

== Exercice 2 : Beam Search

$P(y_1) = [A:0.5, B:0.3, C:0.2]$
$P(y_2 | A) = [A:0.1, B:0.7, C:0.2]$
$P(y_2 | B) = [A:0.4, B:0.1, C:0.5]$
$P(y_2 | C) = [A:0.3, B:0.3, C:0.4]$

Beam search $k=2$ sur 2 pas de temps. Quelles sont les 2 meilleures séquences ?
