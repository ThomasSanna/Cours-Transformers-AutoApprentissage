// Cours Transformers — Séance 5 : Mathématiques Fondamentales
// Master IA — Séance la plus dificile du cours
// Prérequis : calcul diférentiel, algèbre linéaire

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#let warning(body) = hb(text(red) + [#body])

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 5 : Mathématiques Fondamentales")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")
]

#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★★], [*Prérequis :* Séances 1-4])

#pagebreak()

= Introduction

Cette séance est la plus dificile du cours. Nous allons dériver les équations de backpropagation à travers l'attention, la LayerNorm, et analyser les variances. La maîtrise de ces concepts est indispensable pour comprendre FlashAttention, QK-Norm, et le débogage de modèles.


#figure(
  image("figures/backprop-math_153591a6.png", width: 80%),
  caption: [Backpropagation — calcul des gradients dans le réseau],
)

= Backpropagation à travers l'attention

== Rappel : forward de l'attention

$
S &= Q K^T / sqrt(d_k) && (n times n) \\
P &= "softmax"(S) && "ligne par ligne" \\
O &= P V && (n times d_v)
$

où $Q, K in RR^(n times d_k)$, $V in RR^(n times d_v)$.


#figure(
  image("figures/attention-gradient_5ef155b4.png", width: 80%),
  caption: [Gradients de l'attention — rétropropagation],
)

== Gradient par rapport à V

Le calcul le plus simple : $O = P V$. Par la règle de dérivation matricielle :

$ dif(L, V) = P^T dif(L, O) $

*Démonstration :* $O_(i j) = sum_k P_(i k) V_(k j)$, donc $dif(L, V_(k j)) = sum_i P_(i k) dif(L, O_(i j))$, soit $dif(L, V) = P^T dif(L, O)$.

== Gradient par rapport à P

$ dif(L, P) = dif(L, O) V^T $

*Démonstration :* $O_(i j) = sum_k P_(i k) V_(k j)$, donc $dif(L, P_(i k)) = sum_j dif(L, O_(i j)) V_(k j) = (dif(L, O) V^T)_(i k)$.

== Gradient du Softmax

Soit $p = "softmax"(s)$, avec $p_i = e^(s_i) / sum_j e^(s_j)$.

La matrice Jacobienne du softmax est :

$
dif(p_i, s_j) = p_i (delta_(i j) - p_j)
$

où $delta_(i j) = 1$ si $i = j$, $0$ sinon.

*Démonstration :* pour $i = j$, $dif(p_i, s_i) = p_i (1 - p_i)$ ; pour $i != j$, $dif(p_i, s_j) = -p_i p_j$.

Pour le gradient complet par rapport à $S$ :

$
dif(L, S)_(i j) = sum_k dif(L, P)_(i k) dif(P_(i k), S_(i j))
$

Après simplification (voir exercice 1) :

$ dif(L, S) = P ⊙ (dif(L, P) - bold(1) (P ⊙ dif(L, P))^T bold(1)) $

où $bold(1)$ est un vecteur de 1 et $⊙$ le produit de Hadamard.

infobox[
  *Point crucial :* le backward de l'attention nécessite la matrice $S$ (les logits avant softmax).
  C'est pourquoi FlashAttention la *recalcule* pendant le backward au lieu de la stocker.
]

== Gradients par rapport à Q et K

Par la règle de chaîne à travers $S = Q K^T / sqrt(d_k)$ :

$
dif(L, Q) &= dif(L, S) K / sqrt(d_k) \\
dif(L, K) &= dif(L, S)^T Q / sqrt(d_k)
$

warning[
  *Piège :* $dif(L, Q) != dif(L, S) K^T$ ! Vérifiez les dimensions :
  $Q in RR^(n times d_k)$, $S in RR^(n times n)$, $K in RR^(n times d_k)$.
  $S = Q K^T / sqrt(d_k)$, donc $dif S / dif Q = K / sqrt(d_k)$.
]

= Backpropagation de la LayerNorm

== Forward

$
mu &= frac(1, d) sum_(i=1)^d x_i \\
sigma^2 &= frac(1, d) sum_(i=1)^d (x_i - mu)^2 \\
hat(x)_i &= frac(x_i - mu, sqrt(sigma^2 + epsilon)) \\
y_i &= gamma_i hat(x)_i + beta_i
$

== Gradients

$
dif(L, gamma_i) &= dif(L, y_i) hat(x)_i \\
dif(L, beta_i) &= dif(L, y_i) \\
dif(L, hat(x)_i) &= dif(L, y_i) gamma_i
$

Pour $x_i$ :

$
dif(L, x_i) = frac(1, d sqrt(sigma^2 + epsilon)) [d dif(L, hat(x)_i) - sum_(j=1)^d dif(L, hat(x)_j) \
- hat(x)_i sum_(j=1)^d dif(L, hat(x)_j) hat(x)_j]
$

infobox[
  En pratique : utilisez `torch.autograd` pour ne pas avoir à dériver LayerNorm à la main.
  Mais comprendre la formule permet de diagnostiquer des problèmes de gradients.
]


#figure(
  image("figures/matrix-mult_89e76707.jpg", width: 80%),
  caption: [Multiplication matricielle dans l'attention],
)

= Analyse des variances

== Variance du produit scalaire

Soient $q, k in RR^(d_k)$ avec $q_i, k_i ~ N(0, sigma^2)$ (indépendants).

$ "Var"(q.k) = sum_(i=1)^(d_k) "Var"(q_i k_i) = d_k sigma^4 $

(sous l'hypothèse d'indépendance, $E[q_i k_i] = 0$, $E[(q_i k_i)^2] = sigma^4$).

L'écart-type est $sigma_(q k) = sigma^2 sqrt(d_k)$. Il croît avec $sqrt(d_k)$.

== Pourquoi $1/sqrt(d_k)$

Sans scaling, les scores d'attention $s_i dash q.k_i$ ont variance $d_k sigma^4$.

Quand $d_k$ est grand (ex: 64, 128), les scores sont grands en magnitude, poussant le softmax dans des régions de très faible gradient (saturation).

Le scaling $1/sqrt(d_k)$ normalise la variance à $sigma^4$.

infobox[
  La saturation du softmax est un problème fondamental :
  - Si un score est très grand devant les autres → softmax quasi one-hot → gradient ≈ 0
  - Si tous les scores sont proches → softmax uniforme → pas de sélection
  Le scaling $1/sqrt(d_k)$ maintient un bon équilibre.
]

== Variance à travers les résidus

Dans un bloc Pre-LN :

$ x_(l+1) = x_l + "Sublayer"("LN"(x_l)) $

Supposons que Sublayer(LN(x)) ait une variance $sigma_"sub"^2$. Alors :

$ "Var"(x_(l+1)) = "Var"(x_l) + sigma_"sub"^2 $

Après $L$ couches : $"Var"(x_L) = "Var"(x_0) + L sigma_"sub"^2$.

La variance *explose* linéairement avec la profondeur → nécessite une initialisation spéciale ou Pre-LN.

= Initialisation

== Xavier (Glorot)

$ W ~ U(- sqrt(frac(6, n_"in" + n_"out")), + sqrt(frac(6, n_"in" + n_"out"))) $

Préserve la variance sous l'hypothèse d'activations linéaires et de $n_"in" approx n_"out"$.

== Kaiming (He)

$ W ~ N(0, sqrt(frac(2, n_"in"))) $

Adapté pour ReLU (la variance est divisée par 2 car ReLU élimine la moitié des activations).

== Initialisation des Transformers

*Problème spécifique :* l'accumulation des résidus fait croître la variance.

*Solution DeepNet (Wang et al., 2023) :*
$ x_(l+1) = x_l + frac(1, sqrt(L)) "Sublayer"("LN"(x_l)) $

*Solution moderne (Llama, Mistral) :*
- Pre-LN (le gradient passe par le résidu non-normalisé)
- Initialisation des poids avec facteur $1/sqrt(2 n_"layers")$ sur les couches de sortie

= Résumé

1. Le backward de l'attention est complexe mais suit la règle de chaîne standard
2. Le gradient du softmax a une forme particulière : $p_i (delta_(i j) - p_j)$
3. LayerNorm a un backward bien défini (utilisez autograd en pratique)
4. La variance des scores d'attention croît en $sqrt(d_k)$ → scaling nécessaire
5. Les résidus accumulent la variance avec la profondeur

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Gradient du softmax

Soit $s = [s_1, s_2]$ et $p = "softmax"(s)$.
1. Calculez $J = [[dif(p_1, s_1), dif(p_1, s_2)], [dif(p_2, s_1), dif(p_2, s_2)]]$
2. Vérifiez que $J^T bold(1) = 0$ (propriété de conservation de la somme)

== Exercice 2 : Backprop manuelle

Soit $Q = [[1, 0], [2, 1]]$, $K = [[1, 1], [0, 1]]$, $V = [[1, 0], [0, 1]]$.
1. Calculez $S = Q K^T / sqrt(2)$
2. Calculez $P = "softmax"(S)$ ligne par ligne
3. Calculez $O = P V$
4. Sachant $dif(L, O) = [[1, 0], [0, 1]]$, calculez $dif(L, V)$

== Exercice 3 : Analyse de variance

Calculez la variance des scores d'attention $S_(i j)$ pour $d_k = 64$ avec $q_i, k_i ~ N(0, 1)$.
1. Avant scaling (sans $1/sqrt(d_k)$)
2. Après scaling
3. Pour $d_k = 128$, que deviennent ces valeurs ?
