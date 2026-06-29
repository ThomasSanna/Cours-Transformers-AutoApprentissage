// Cours Transformers — Séance 13 : Fine-tuning Efficace (LoRA, PEFT)
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#align(center)[#text(size: 24pt, weight: "bold", "S13 : Fine-tuning Efficace") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★], [*Prérequis :* S6])
#pagebreak()

= Le coût du full fine-tuning

Pour Llama 2 7B : chaque checkpoint = 14 GB (poids) + 56 GB (optimizer Adam) = 70 GB.

Pour une tâche : stocker un modèle complet. Pour 10 tâches : 10 modeles complets. C'est intenable.


#figure(
  image("figures/lora-diagram_6cbbb63f.webp", width: 80%),
  caption: [LoRA — adaptation bas-rang avec décomposition],
)

= LoRA — Low-Rank Adaptation

== Principe

Les poids d'un modèle pré-entraîné ont un faible rang intrinsèque. On peut les adapter en ajoutant une mise à jour de bas rang :

$ W' = W_0 + Delta W = W_0 + B A $

où $B in RR^(d_"out" times r)$, $A in RR^(r times d_"in")$, $r << min(d_"in", d_"out")$.

== Initialisation

- $A$ : initialisé avec Kaiming uniform (aléatoire)
- $B$ : initialisé à zéro
- Donc $Delta W = 0$ au début de l'entraînement

== Scaling

$ W' = W_0 + frac(alpha, r) B A $

$alpha$ est un hyperparamètre qui contrôle l'ampleur de la mise à jour. L'utilisation de $frac(alpha, r)$ évite de changer le LR entre les runs avec différents $r$.

infobox[
  $alpha = 2r$ est un bon point de départ.
  Le rang $r$ typique : $r in {8, 16, 32, 64}$.
  Plus $r$ est grand, plus l'adaptation est expressive, plus c'est coûteux.
]

== Où appliquer LoRA ?

| Cible | Paramètres | Impact |
|------|-----------|--------|
| $W_q, W_k, W_v$ (attention) | 3 matrices | Fort |
| $W_o$ (projection sortie) | 1 matrice | Modéré |
| $W_1, W_2$ (FFN) | 2 matrices | Faible |
| Tous les poids | ~100% | Maximal |

En pratique : $W_q, W_k, W_v, W_o$ de l'attention suffit pour la plupart des tâches.

== Nombre de paramètres

Pour $W_q$ avec $d_"in" = d_"out" = 4096$ et $r = 8$ :
- $A : 8 times 4096 = 32768$ paramètres
- $B : 4096 times 8 = 32768$ paramètres
- Total : 65536 paramètres (vs 16,777,216 pour le full rank)

*Ratio :* $0.4%$ des paramètres de la couche.


#figure(
  image("figures/peft-methods_1887827f.png", width: 80%),
  caption: [Méthodes PEFT — comparaison des approches],
)

= Autres méthodes PEFT

== Adapters

$ h <- h + "GELU"(h W_"down") W_"up" $

où $W_"down" in RR^(d times r)$, $W_"up" in RR^(r times d)$ (bottleneck).

== Prefix Tuning

Ajouter des tokens spéciaux appris au début de la séquence (dans les Key-Values de l'attention).

== Prompt Tuning

$ P = [p_1, p_2, ..., p_k] $ où $p_i$ sont des *soft prompts* (vecteurs continus appris).

== DoRA

$ W' = m frac(W_0 + B A, ||W_0 + B A||) $ (LoRA avec normalisation directionnelle)

= Comparaison

| Méthode | Paramètres ajoutés | Mémoire | Qualité |
|---------|-------------------|---------|---------|
| Full FT | 100% | 4× modèle | Référence |
| LoRA | 0.1-2% | 1.2× modèle | ~Full FT |
| Adapters | 1-5% | 1.5× modèle | ~Full FT |
| Prefix Tuning | 0.01% | 1.01× modèle | -0.5% |
| Prompt Tuning | 0.001% | 1.001× modèle | -1-2% |

#pagebreak()

= Exercices

1. *Implémentez LoRA :* Créez une classe `LinearWithLoRA` qui transforme un `nn.Linear` en version LoRA. Testez sur une petite tâche de régression.

2. *Fine-tuning :* Fine-tunez Llama 2 7B (ou Gemma 2B) sur un dataset de dialogue avec LoRA ($r=8$, puis $r=64$). Comparez la qualité et la mémoire.

3. *Analyse :* Pourquoi LoRA fonctionne-t-il ? Que signifie "le poids a un faible rang intrinsèque" ?
