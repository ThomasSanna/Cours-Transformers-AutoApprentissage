// Cours Transformers — Séance 4 : Entraînement des Transformers
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 4 : Entraînement des Transformers")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")
]
#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★], [*Prérequis :* Séances 1-3])

#pagebreak()

= Optimizer


#figure(
  image("figures/adam-optimizer_4f6cd4cf.png", width: 80%),
  caption: [Algorithme Adam — optimisation adaptative],
)

== Adam (Adaptive Moment Estimation)

Adam combine :
- *Momentum* : moyenne mobile des gradients (direction)
- *RMSProp* : moyenne mobile des gradients au carré (taille de pas adaptative)

$
m_t &= beta_1 m_(t-1) + (1 - beta_1) g_t \
v_t &= beta_2 v_(t-1) + (1 - beta_2) g_t^2 \
hat(m)_t &= m_t / (1 - beta_1^t) \
hat(v)_t &= v_t / (1 - beta_2^t) \
theta_t &= theta_(t-1) - eta dot hat(m)_t / (sqrt(hat(v)_t) + epsilon)
$

Paramètres par défaut : $beta_1 = 0.9$, $beta_2 = 0.999$, $epsilon = 10^(-8)$.


#figure(
  image("figures/adamw_017ccc61.png", width: 80%),
  caption: [AdamW — weight decay découplé de l'optimisation],
)

== AdamW

*Problème d'Adam :* le weight decay est mal implémenté. Dans Adam, $L_2$ regularization et Adam interagissent mal.

*Solution AdamW :* découpler le weight decay de l'optimizer :

$ theta_t = theta_(t-1) - eta ( hat(m)_t / (sqrt(hat(v)_t) + epsilon) + lambda theta_(t-1) ) $

=

#figure(
  image("figures/adam-optimizer_59bda1ae.png", width: 80%),
  caption: [Learning Rate Schedule — warmup et decay],
)

= Learning Rate Schedule

== Noam (ou "Transformer schedule")

Vaswani et al. proposent un scheduler spécifique :

$
"lr"(s) = d_"model"^(-0.5) dot min(s^(-0.5), s dot w^(-1.5))
$

où $s$ est le numéro du pas d'optimisation et $w$ le nombre de pas de warmup (4000 dans le papier).

*Interprétation :*
1. *Phase warmup* (croissance linéaire) : le LR augmente de 0 jusqu'à $1/sqrt("warmup")$
2. *Phase decay* (décroissance inverse-sqrt) : le LR décroît en $1/sqrt(s)$

== Pourquoi le warmup ?

Au début de l'entraînement, les poids sont aléatoires. Sans warmup :
- Les premiers gradients sont très grands (désalignement des projections Q/K/V)
- L'attention est déséquilibrée (quelques tokens dominent)
- Les mises à jour agressives peuvent déstabiliser l'entraînement

Le warmup permet au modèle de "trouver ses marques" avant d'appliquer des LR plus grands.

infobox[
  Le warmup est *crucial* pour les Transformers, particulièrement Post-LN.
  Sans lui, l'entraînement diverge souvent dans les premières centaines de steps.
]

= Initialisation des poids

== Xavier / Glorot

Pour une couche linéaire $y = W x + b$ :

$ W ~ U(-sqrt(6 / (n_"in" + n_"out")), +sqrt(6 / (n_"in" + n_"out"))) $

Préserve la variance à travers les couches (pour les activations symétriques comme tanh).

== Kaiming / He

Adapté pour ReLU :

$ W ~ N(0, sqrt(2 / n_"in")) $

== Problème spécifique aux Transformers

Les connexions résiduelles causent une accumulation de variance : après $L$ couches, la variance est $L$ fois plus grande.

*Solutions :*
- Initialisation réduite : $W ~ N(0, sqrt(2 / (n_"in" L)))$
- DeepNet : ré-échelonner les résidus par $1/sqrt(L)$
- Pre-LN : le résidu passe _avant_ la normalisation, atténuant le problème

= Régularisation

== Dropout

Pendant l'entraînement, désactiver aléatoirement des neurones avec probabilité $p$.

Dans le Transformer original :
- Dropout $p = 0.1$ après chaque sous-couche
- Dropout $p = 0.1$ sur les embeddings
- Dropout $p = 0.1$ sur les poids d'attention (juste avant softmax)

== Label Smoothing

Remplacer les cibles one-hot par des cibles "adoucies" :

$ y_"ls" = (1 - epsilon) y_"onehot" + epsilon / K $

où $K$ est la taille du vocabulaire et $epsilon = 0.1$.

$ L = -sum_k y_"ls"(k) log p(k) $

*Avantage :* le modèle est moins confiant, meilleure généralisation.
*Attention :* $epsilon$ trop grand → sous-apprentissage.

= Métriques

== Perplexité

$ "PPL" = exp(L) = exp(-frac(1, T) sum_(t=1)^T log p(y_t | y_(< t), x)) $

*Interprétation :* "l'inverse de la probabilité moyenne par token". PPL = 10 signifie que le modèle est aussi "surpris" que de devoir choisir parmi 10 équiprobables.

== BLEU (papier original)

Mesure de qualité de traduction basée sur la précision des n-grammes :

$
"BLEU" = "BP" dot exp(sum_(n=1)^N w_n log p_n)
$

où $p_n$ est la précision des n-grammes et $"BP"$ la pénalité de brièveté.

= Résumé

1. *AdamW* : optimizer standard avec weight decay découplé
2. *Noam schedule* : warmup linéaire + decay inverse-sqrt
3. *Initialisation* : Xavier/Kaiming, attention à l'accumulation résiduelle
4. *Dropout* : $p = 0.1$ après sous-couches et embeddings
5. *Label smoothing* : $epsilon = 0.1$ pour une meilleure calibration

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Noam Schedule

Soit $d_"model" = 512$, $"warmup" = 4000$.

1. Calculez le LR aux steps 1, 1000, 4000, 10000, 50000.
2. Quelle est la valeur maximale du LR ?

== Exercice 2 : Label Smoothing

Soit $K = 5$, $epsilon = 0.1$, et une distribution prédite $p = [0.6, 0.2, 0.1, 0.05, 0.05]$.
La cible est la classe 0 ($y_"onehot" = [1, 0, 0, 0, 0]$).

1. Calculez $y_"ls"$
2. Calculez la loss cross-entropy avec et sans label smoothing
