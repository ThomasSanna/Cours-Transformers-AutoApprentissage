// Cours Transformers — Séance 12 : Scaling Laws
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#align(center)[#text(size: 24pt, weight: "bold", "S12 : Scaling Laws") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★], [*Prérequis :* notions de stats])
#pagebreak()


#figure(
  image("figures/scaling-law_68cf20b6.png", width: 80%),
  caption: [Scaling laws — loi de puissance loss vs paramètres],
)

= Les lois de puissance

La loss d'un LM suit une loi de puissance avec 3 facteurs :

$ L(N, D) approx E + A/N^alpha + B/D^beta $

où $N$ = paramètres, $D$ = tokens, $E$ = loss irréductible (entropie du langage).

infobox[Si $N -> oo$ et $D -> oo$, la loss tend vers $E$, la borne fondamentale du langage.]

= Kaplan et al. (2020)

*Découverte :* les grands modèles sont plus sample-efficient.

$ L(N) prop N^(-alpha_N), quad alpha_N approx 0.076 $
$ L(D) prop D^(-alpha_D), quad alpha_D approx 0.095 $

*Allocation optimale pour un budget $C$ fixe :*
$ N_"opt" prop C^0.73, quad D_"opt" prop C^0.27 $

*Interprétation :* si le budget ×10, les paramètres ×5.3 et les données ×1.9.

*Limite :* les modèles de l'époque (2020) étaient sous-entraînés — les points d'expérience ne permettaient pas de voir la vraie courbe.


#figure(
  image("figures/chinchilla_777865db.png", width: 80%),
  caption: [Chinchilla — allocation optimale du compute],
)

= Chinchilla (Hoffmann et al., 2022)

== Résultat

$ N_"opt" prop C^0.50, quad D_"opt" prop C^0.50 $

*Interprétation :* doubler le budget → doubler à la fois les paramètres ET les données.

== Le compute optimal

Pour un budget $C = 6 N D$ (6 FLOPs par paramètre par token) :

$ N_"opt" = k_N C^0.5, quad D_"opt" = k_D C^0.5 $

où $k_N$, $k_D$ dépendent de la qualité des données.

*Chinchilla (70B) :* 70B paramètres, 1.4T tokens, même compute que Gopher (280B, 300B tokens). Résultat : meilleur que Gopher sur tous les benchmarks.

== Controverse Kaplan vs Chinchilla

Différence expliquée par (Pearce & Song, 2024) :
1. Kaplan comptait les *non-embedding parameters*
2. Kaplan utilisait des *petites échelles* avec extrapolation
3. Recalculé : $alpha approx 0.51$, cohérent avec Chinchilla

infobox[Consensus actuel : Chinchilla a raison. La formule $C = 6 N D$ est la référence. Tous les modèles modernes (Llama 3, DeepSeek) suivent le ratio Chinchilla.]

= Data-Constrained Scaling

Quand on ne peut pas augmenter la data (domaine médical, juridique) :

*Muennighoff et al. (2023) :*
- Jusqu'à 4 epochs sur les mêmes données → peu de perte
- Au-delà : rendement décroissant
- Solution : plus de paramètres + plus d'epochs

$ L(N, D_R) $ où $D_R$ est la taille des données avec répétition.

*Règle :* si la data est limitée, augmenter les paramètres plus que le ratio Chinchilla.

= Compute budget et stratégies

| Budget | Stratégie Chinchilla | Exemple |
|--------|---------------------|---------|
| $10^20$ FLOPs | 400M params, 40B tokens | Petit TP |
| $10^22$ FLOPs | 7B params, 300B tokens | Llama 2 7B |
| $10^24$ FLOPs | 70B params, 1.4T tokens | Chinchilla |
| $10^25$ FLOPs | 400B params, 15T tokens | Llama 3 405B |

= Au-delà : Inference Scaling

*Test-time compute :* allouer plus de compute à l'inférence (chain-of-thought, best-of-N).

$ L_"inference"(C_"test") prop C_"test"^(-beta) $

où $beta$ est le scaling exponent *au moment de l'inférence* (o1/o3).

= Exercices

1. *Calculateur :* Pour un budget de $10^22$ FLOPs, combien de paramètres et tokens selon Kaplan ? Selon Chinchilla ?

2. *Expérience :* Entraînez des petits Transformers (1M, 2M, 5M, 10M, 20M params) sur des datasets de taille variable. Tracez $L(N)$ en log-log. Extrayez $alpha_N$.

3. *Analyse :* Pourquoi Chinchilla est-il meilleur que les modèles précédents alors qu'il a moins de paramètres que GPT-3 ?
