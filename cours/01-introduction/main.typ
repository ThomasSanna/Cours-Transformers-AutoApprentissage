// Cours Transformers — Séance 1 : Des RNNs à l'Attention
// Master IA
// Compiler : typst compile main.typ

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")

// Boîte highlight utilitaire
#let hb(body) = {
  box(
    width: 100%,
    fill: luma(245),
    inset: 12pt,
    stroke: 0.5pt + luma(180),
    radius: 4pt,
    body,
  )
}

// Boîte définition
#let defn(body) = hb([*Définition.* #body])

// Boîte info
#let infobox(body) = hb([*À retenir.* #body])

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 1 : Des RNNs à l'Attention")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")
]

#v(1em)

#grid(
  columns: (1fr, 1fr, 1fr),
  [*Durée :* 3h],
  [*Difficulté :* ★★],
  [*Prérequis :* DL, algèbre linéaire],
)

#v(0.5em)

#grid(
  columns: (1fr, 1fr),
  [*Objectifs :* Comprendre les limites des RNNs, le mécanisme d'attention, et la motivation du Transformer],
  [*Mots-clés :* RNN, LSTM, séquence, alignement, parallélisation],
)

#pagebreak()

= Introduction

Les réseaux de neurones récurrents (RNNs) ont dominé le traitement des séquences pendant des années : traduction, génération, reconnaissance vocale. Pourtant, leurs limitations sont fondamentales.

En 2017, Vaswani et al. proposent une rupture : supprimer la récurrence et utiliser _uniquement_ l'attention. Cette séance pose les bases de cette révolution.

#pagebreak()

= RNN, LSTM et leurs limites


#figure(
  image("figures/rnn-arch_2739c967.png", width: 80%),
  caption: [Architecture d'un RNN simple avec boucle de récurrence],
)

== Le RNN simple

Un RNN traite une séquence $bold(x)_1, ..., bold(x)_T$ en maintenant un état caché $bold(h)_t$ :

$ bold(h)_t = tanh(bold(W)_h bold(h)_(t-1) + bold(W)_x bold(x)_t + bold(b)) $

La sortie :
$ bold(y)_t = bold(W)_y bold(h)_t + bold(b)_y $

*Propriété fondamentale :* le calcul de $bold(h)_t$ dépend de $bold(h)_(t-1)$. L'opération est _séquentielle_ : on ne peut pas calculer $bold(h)_5$ avant $bold(h)_4$.

== Le vanishing gradient

La rétropropagation à travers le temps (BPTT) déroule le graphe sur $T$ pas. Le gradient de $L$ par rapport à $bold(h)_0$ :

$ frac(dif L, dif bold(h)_0) = frac(dif L, dif bold(h)_T) product_(k=1)^T "diag"(sigma'(...)) bold(W)_h $

C'est un _produit de Jacobiens_. Si $|bold(W)_h| < 1$, le produit tend exponentiellement vers zéro : c'est le _vanishing gradient_. Si $|bold(W)_h| > 1$, il explose.

infobox[
  Plus la séquence est longue, plus le problème est sévère.
  Les RNNs peinent à capturer des dépendances au-delà de ~20 pas de temps.
]


#figure(
  image("figures/lstm-cell_b6a2b975.png", width: 80%),
  caption: [Cellule LSTM — portes d'oubli, d'entrée et de sortie],
)

== LSTM : une solution partielle

Les LSTMs (Hochreiter & Schmidhuber, 1997) ajoutent une mémoire $bold(c)_t$ avec des portes :

$
bold(f)_t &= sigma(bold(W)_f [bold(h)_(t-1); bold(x)_t] + bold(b)_f) #h(1em) "porte d'oubli" \
bold(i)_t &= sigma(bold(W)_i [bold(h)_(t-1); bold(x)_t] + bold(b)_i) #h(1em) "porte d'entrée" \
tilde(bold(c))_t &= tanh(bold(W)_c [bold(h)_(t-1); bold(x)_t] + bold(b)_c) #h(1em) "candidat" \
bold(c)_t &= bold(f)_t ⊙ bold(c)_(t-1) + bold(i)_t ⊙ tilde(bold(c))_t #h(1em) "mise à jour" \
bold(h)_t &= bold(o)_t ⊙ tanh(bold(c)_t) #h(1em) "sortie"
$

Le chemin additif $bold(c)_t = bold(f)_t ⊙ bold(c)_(t-1) + ...$ atténue le vanishing gradient : le gradient peut passer sans écrasement multiplicatif.

*Mais :*
- La parallélisation reste impossible (dépendance séquentielle)
- La mémoire long-terme plafonne à ~200 pas en pratique
- Le coût computationnel par pas reste élevé

== Le vrai problème : la parallélisation

Le vrai problème n'est pas uniquement la mémoire, c'est l'impossibilité de paralléliser.

Dans un RNN, tout est séquentiel. Les GPU excellent sur des opérations parallélisables (matrices), mais chaque pas de temps force une dépendance de données.

infobox[
  *Question-clé :* Et si on supprimait la récurrence et qu'on utilisait l'attention comme _seul_ mécanisme ?
]

= Sequence-to-Sequence


#figure(
  image("figures/rnn-arch_f794bbb9.png", width: 80%),
  caption: [Architecture Seq2Seq encodeur-décodeur],
)

== Architecture encodeur-décodeur

Le cadre Seq2Seq (Sutskever et al., 2014) a deux phases :
1. *Encodeur :* lit la source $bold(x)_1, ..., bold(x)_m$ et produit un vecteur de contexte $bold(c)$
2. *Décodeur :* génère la cible $bold(y)_1, ..., bold(y)_n$ conditionné par $bold(c)$

Version originale :
$ bold(c) = bold(h)_m $ (dernier état de l'encodeur)
$ bold(s)_t = f(bold(y)_(t-1), bold(s)_(t-1), bold(c)) $
$ P(bold(y)_t | ...) = "softmax"(bold(W)_s bold(s)_t + bold(b)_s) $

*Problème :* $bold(c)$ est un goulot d'étranglement. Toute l'information de la phrase source (quelle que soit sa longueur) doit tenir dans un vecteur de taille fixe.

== La dégradation avec la longueur

Cho et al. (2014) montrent que la qualité de traduction chute avec la longueur :
- Phrases < 20 mots : bonne qualité
- Phrases > 40 mots : dégradation sévère

Le réseau "oublie" le début de la phrase.

#pagebreak()


#figure(
  image("figures/rnn-arch_dae5dd3e.png", width: 80%),
  caption: [Mécanisme d'attention — alignement entre source et cible],
)

= L'attention de Bahdanau (2015)

== L'idée

Plutôt qu'un vecteur de contexte _unique_, on calcule un vecteur de contexte _dynamique_ à chaque pas $t$, en regardant sélectivement la source.

== Le mécanisme en 3 étapes

*Étape 1 : Scores d'alignement.* Pour chaque position source $j$ :

$ e_(t j) = bold(v)_a^T tanh(bold(W)_a bold(s)_(t-1) + bold(U)_a bold(h)_j) $

$bold(v)_a$, $bold(W)_a$, $bold(U)_a$ sont des paramètres appris (attention _additive_).

*Étape 2 : Poids d'attention.* Normalisation par softmax :

$ alpha_(t j) = exp(e_(t j)) / (sum_(k=1)^m exp(e_(t k))) $

*Étape 3 : Contexte.* Moyenne pondérée des états cachés source :

$ bold(c)_t = sum_(j=1)^m alpha_(t j) bold(h)_j $

== Interprétation

Les $alpha_(t j)$ forment une matrice d'alignement. Exemple pour "Je suis étudiant" → "I am a student" :
- $alpha_(1,1)$ élevé : "Je" → "I"
- $alpha_(2,2)$ élevé : "suis" → "am"
- $alpha_(3,3)$ élevé : "étudiant" → "student"

L'attention apprend _l'alignement_ entre les langues sans supervision explicite d'alignement.

== Additive vs multiplicative

Luong et al. (2015) proposent des variantes :

$e_(t j) = bold(s)_(t-1)^T bold(h)_j$ (dot product — le plus simple)
$e_(t j) = bold(s)_(t-1)^T bold(W)_a bold(h)_j$ (général — avec matrice apprise)

Le dot product est le plus efficace ($O(d)$) mais exige des dimensions compatibles.

= Ce qui reste à résoudre

L'attention de Bahdanau résout le goulot d'étranglement, _mais ne résout pas la parallélisation_ :

1. L'*encodeur* reste un RNN (calcul séquentiel des $bold(h)_j$)
2. Le *décodeur* reste un RNN (calcul séquentiel des $bold(s)_t$)
3. L'attention est un _correctif_, pas un _remplacement_

infobox[
  *La question de Vaswani et al. (2017) :*
  "Et si on supprimait _complètement_ la récurrence, et qu'on utilisait l'attention comme _seul_ mécanisme ?"
]

= Résumé

*Ce qu'il faut retenir :*
1. Les RNNs traitent les séquences séquentiellement → pas de parallélisation
2. Le vanishing gradient limite la mémoire long-terme
3. L'attention de Bahdanau résout le goulot d'étranglement du contexte
4. Mais l'attention _dans_ un RNN n'est pas suffisante

*Prochaine séance :* le Transformer supprime toute récurrence et utilise l'attention seule.

#align(right)[
  *Lectures :* \
  Bahdanau et al., "Neural Machine Translation by Jointly Learning to Align and Translate" (2015) \
  Luong et al., "Effective Approaches to Attention-based NMT" (2015)
]

#pagebreak()

= Annexe — Exercices

== Exercice 1 : Vanishing gradient

Soit un RNN linéaire ($sigma(x)=x$) avec $w_h = 0.5$.

1. Calculez $dif(L, h_0)$ pour $L = (h_3 - y)^2$ où $h_t = w_h h_(t-1) + w_x x_t$.
2. Limite quand $T -> oo$ ?
3. Même question avec $w_h = 1.5$.

== Exercice 2 : Poids d'attention

États source : $bold(h)_1 = [1,0]^T$, $bold(h)_2 = [0,1]^T$, $bold(h)_3 = [1,1]^T$.
État décodeur : $bold(s)_0 = [0.5, 0.5]^T$.

Avec le dot product (sans paramètres) :
1. Scores $e_(0j) = bold(s)_0^T bold(h)_j$
2. Poids $alpha_(0 j)$
3. Contexte $bold(c)_0$
