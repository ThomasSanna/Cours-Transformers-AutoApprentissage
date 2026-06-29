// Cours Transformers — Séance 11 : Mixture of Experts (MoE)
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#import "@preview/fletcher:0.5.5" as f: diagram, node, edge

#align(center)[#text(size: 24pt, weight: "bold", "S11 : Mixture of Experts") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★★], [*Prérequis :* S2, S8])
#pagebreak()

#figure(
  f.diagram(
    spacing: (2.5em, 2em),
    node-stroke: 0.6pt, node-fill: luma(240),
    f.node((0,0), [Token $x$], fill: luma(200)),
    f.node((0,1), [Routeur (Gating)], fill: luma(210)),
    f.node((-2,2), [Expert 1], fill: luma(180)),
    f.node((-0.7,2), [Expert 2], fill: luma(180)),
    f.node((0.7,2), [...], fill: luma(180)),
    f.node((2,2), [Expert $E$], fill: luma(180)),
    f.node((0,3), [Somme pondérée $sum_i G_i(x) E_i(x)$]),
    f.node((0,4), [Sortie], fill: luma(200)),
    f.edge((0,0),(0,1)),
    f.edge((0,1),(-2,2), label: [$G_1$]), f.edge((0,1),(-0.7,2), label: [$G_2$]),
    f.edge((0,1),(0.7,2)), f.edge((0,1),(2,2), label: [$G_E$]),
    f.edge((-2,2),(0,3)), f.edge((-0.7,2),(0,3)),
    f.edge((0.7,2),(0,3)), f.edge((2,2),(0,3)),
    f.edge((0,3),(0,4)),
  ),
  caption: [Architecture Mixture of Experts — un routeur aiguille chaque token vers $k$ experts sélectionnés],
)
#v(0.5em)


#figure(
  image("figures/moe-arch_61a9c07a.jpg", width: 80%),
  caption: [Architecture Mixture of Experts],
)

= Principe du MoE

Un bloc MoE remplace le FFN dense par plusieurs "experts" (FFN) et un routeur qui sélectionne un sous-ensemble pour chaque token.

$ y = sum_(i=1)^E G(x)_i "FFN"_i(x) $

où $E$ est le nombre d'experts et $G(x)_i$ est le poids du routeur pour l'expert $i$.

infobox[
  *Idée :* plus de paramètres total, mais le même coût de calcul (seuls $k$ experts sont actifs par token).
  Exemple : Mixtral 8x7B a 47B paramètres total, mais seulement 13B actifs.
]


#figure(
  image("figures/sparse-moe_9315f63c.jpg", width: 80%),
  caption: [Routage sparse — top-k selection d'experts],
)

= Routage (Gating)

== Top-K routing standard

$ G(x) = "softmax"(x W_"gate") $ (probabilités pour chaque expert)
$ G_("top-k")(x)_i = cases(G(x)_i, "si" G(x)_i in "TopK"(G(x), k), 0, "sinon") $

*Top-1 (Switch Transformer) :* $k = 1$ — chaque token va à l'expert le mieux noté.
*Top-2 (Mixtral, DeepSeek) :* $k = 2$ — meilleur compromis qualité-efficacité.

== Routage soft vs hard

*Soft routing :* $G(x)_i$ non-nul pour tous les experts (pas de sparsité réelle).
*Hard routing (top-k) :* la plupart des $G(x)_i$ sont nuls — c'est ce qui donne l'efficacité.


#figure(
  image("figures/expert-routing_c250493d.jpg", width: 80%),
  caption: [Load balancing des tokens entre experts],
)

= Load Balancing

== Problème

Le routeur apprend rapidement à *toujours* choisir les mêmes experts → les autres experts ne sont jamais entraînés.

== Auxiliary Loss

$ L_"bal" = alpha E sum_(i=1)^E f_i P_i $

où $f_i = frac(1, T) sum_(x in X) bb(1)[G(x) = i]$ (fraction de tokens assignés à l'expert $i$)
et $P_i = frac(1, T) sum_(x in X) G(x)_i$ (probabilité moyenne d'assignation).

$alpha$ contrôle le trade-off (typiquement $10^(-2)$).

== Capacity Factor et Token Dropping

Chaque expert a une capacité maximale : $"capacity" = ceil(k T / E c)$ où $c$ est le capacity factor.

Si un expert reçoit plus de tokens que sa capacité, les excédents sont *dropped* (passent par un résidu).

infobox[
  Un $c$ trop bas → beaucoup de tokens dropped (perte d'information).
  Un $c$ trop haut → pas d'économie de calcul (les experts traitent presque tous les tokens).
  La valeur standard est $c = 1.25$.
]

= Architectures MoE modernes

== Mixtral 8x7B

- $E = 8$ experts, $k = 2$ (top-2)
- 47B paramètres total, 13B actifs
- Chaque expert a la même architecture que Mistral 7B
- Routage toutes les 4 couches (alternance dense/MoE)

== DeepSeek V3

- $E = 256$ experts, $k = 8$
- **Expert partagé :** 1 expert toujours activé (connaissance générale)
- **Loss-Free Balancing :** pas de gradient parasite
  $ g_(i,t) = cases(s_(i,t) + b_i, "si dans top-K", 0, "sinon") $
  $ b_i <- b_i + eta "sign"(c_i - bar(c)) $
- **Fine-grained experts :** experts plus petits (d_ff réduit), plus nombreux

== Llama 4 (Maverick)

- $E = 128$ experts, $k approx 2$
- 1 expert partagé
- Alternance : blocs denses + blocs MoE

= Défis du MoE

| Défi | Problème | Solution |
|------|----------|----------|
| Communication | All-to-all entre GPUs | Parallélisation d'experts |
| Instabilité | Routeur instable | z-loss, load balancing |
| Fine-tuning | Experts sous-entraînés | Échantillonnage équilibré |
| Inférence | GPUs sous-utilisés | Batching expert-aware |

#pagebreak()

= Annexe — Exercices

== Exercice : Implémentation MoE

1. Implémentez un `SparseMoEBlock` avec $E=4$, $k=2$
   - Routeur linéaire + softmax + top-k
   - 4 FFN experts
   - Agrégation pondérée

2. Ajoutez la loss de load balancing

3. Entraînez sur un petit dataset et visualisez la distribution des tokens par expert

4. Comparez MoE vs dense sur le même compute budget
