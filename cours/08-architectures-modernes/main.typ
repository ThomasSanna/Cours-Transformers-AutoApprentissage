// Cours Transformers — Séance 8 : Normalization & Architecture Variants
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 8 : Normalization & Architecture Variants")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★], [*Prérequis :* S1-5])
#pagebreak()

= LayerNorm : détail

$
mu &= frac(1, d) sum_(i=1)^d x_i \
sigma^2 &= frac(1, d) sum_(i=1)^d (x_i - mu)^2 \
hat(x)_i &= frac(x_i - mu, sqrt(sigma^2 + epsilon)) \
y_i &= gamma_i hat(x)_i + beta_i
$

Coût : 2 réductions (moyenne, variance) + 1 division + 1 multiplication.


#figure(
  image("figures/layernorm-rmsnorm_d8a01b81.png", width: 80%),
  caption: [Comparaison LayerNorm et RMSNorm],
)

= RMSNorm

RMSNorm (Zhang & Sennrich, 2019) simplifie LayerNorm en supprimant le mean-centering :

$ "RMS"(x) = sqrt(frac(1, d) sum_(i=1)^d x_i^2) $
$ bar(x)_i = frac(x_i, "RMS"(x)) dot gamma_i $

*Différence clé :* pas de soustraction de la moyenne.
*Pourquoi ça marche :* l'essentiel de la normalisation est le rescaling, pas le re-centering.
*Avantage :* 15-20% plus rapide (1 réduction au lieu de 2).

infobox[
  RMSNorm est utilisé par _tous_ les modèles modernes : Llama, Mistral, DeepSeek, Gemma.
]


#figure(
  image("figures/preln-postln_3d49a38b.png", width: 80%),
  caption: [Pre-LN vs Post-LN — position de la normalisation],
)

= Pre-LN vs Post-LN

== Post-LN (original Transformer)

$ x' = "LN"(x + "Sublayer"(x)) $

*Problème :* le gradient doit traverser LN dans le chemin résiduel → instabilité dans les couches profondes.
*Conséquence :* nécessite un warmup long et un LR faible.

== Pre-LN (standard moderne)

$ x' = x + "Sublayer"("LN"(x)) $

*Avantage :* le chemin résiduel $x$ reste non-normalisé → le gradient passe sans atténuation.
*Stabilité :* pas de warmup nécessaire, LR plus élevé possible.

== Compromis

| Critère | Post-LN | Pre-LN |
|---------|---------|--------|
| Stabilité gradients | ✗ Instable | ✓ Stable |
| Qualité (à iso-stabilité) | ✓ Meilleure | Bonne |
| Utilisation | BERT, T5 original | GPT, Llama, Mistral |

= QK-Normalization

Normaliser $Q$ et $K$ avant le produit scalaire :

$ "Attention"(Q, K, V) = "softmax"(frac("RMSNorm"(Q) "RMSNorm"(K)^T, sqrt(d_k))) V $

*Pourquoi :* les logits d'attention explosent avec la longueur de séquence (accumulation de variance). QK-Norm stabilise.

*Placement critique :* avant RoPE, pas après (sinon les rotations sont perturbées).

Utilisé par : PaLM, GPT-4 (rumoré), OLMo 2.


#figure(
  image("figures/layernorm-rmsnorm_46a990a6.png", width: 80%),
  caption: [Fonctions d'activation modernes : GELU, SwiGLU],
)

= Activation Functions

== ReLU (original)

$ "ReLU"(x) = max(0, x) $

Simple mais problème du "dying ReLU".

== GELU (GPT-3, BERT)

$ "GELU"(x) = x Phi(x) $ où $Phi$ est la CDF gaussienne.

Approximation : $"GELU"(x) approx 0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))$.

== SwiGLU (standard moderne)

$ "SwiGLU"(x, W_1, W_2, W_3) = ("SiLU"(x W_1) ⊙ (x W_2)) W_3 $

où $"SiLU"(x) = x sigma(x)$.

*Avantage :* meilleure qualité que ReLU/GELU à iso-compute.
*Inconvénient :* 3 matrices au lieu de 2 → 50% plus de paramètres dans le FFN.

= Synthèse : bloc moderne (Llama 3)

$ x_1 = "RMSNorm"(x) $
$ x_2 = x + "GQA-with-RoPE"(x_1) $
$ x_3 = "RMSNorm"(x_2) $
$ x_4 = x_2 + "SwiGLU"(x_3) $

Composants clés : Pre-RMSNorm + RoPE + SwiGLU + GQA + pas de biais.

#pagebreak()

= Annexe — Exercices

== Exercice 1 : RMSNorm vs LayerNorm

1. Implémentez RMSNorm en PyTorch
2. Comparez le temps d'exécution avec LayerNorm (1000 forward passes sur un vecteur de taille 4096)
3. Vérifiez que les gradients sont bien propagés

== Exercice 2 : Pre-LN vs Post-LN

1. Implémentez un petit Transformer avec les deux variantes
2. Entraînez sur WikiText-2
3. Comparez : loss, variance des gradients, stabilité
