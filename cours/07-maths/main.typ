// Cours Transformers — Séance 7 : Positional Encodings Avancés
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])

#align(center)[
  #text(size: 24pt, weight: "bold", "Séance 7 : Positional Encodings Avancés")
  #linebreak()
  #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em)
#grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★★], [*Prérequis :* S1-5])
#pagebreak()

= Limitations du PE sinusoïdal

Le PE sinusoïdal original a plusieurs limitations :
1. *Fixe* : pas de paramètre appris, pas adaptable à la tâche
2. *Absolu* : ne capture pas directement les relations relatives
3. *Extrapolation limitée* : les positions non vues en entraînement ont des embeddings différents

Les méthodes modernes (RoPE, ALiBi) résolvent ces problèmes.


#figure(
  image("figures/rope-embedding_dfbd268a.png", width: 80%),
  caption: [Rotary Position Embedding — rotation de Q et K],
)

= RoPE — Rotary Position Embedding

== Intuition

RoPE (Su et al., 2021) applique une *rotation* aux vecteurs $q$ et $k$ avant le produit scalaire, avec un angle qui dépend de la position.

Au lieu d'ajouter un vecteur positionnel aux embeddings, RoPE *transforme* les matrices $Q$ et $K$.

== Formule exacte

Pour une position $m$ et une dimension $i$, on applique une rotation $R(m theta_i)$ à chaque paire $(x_(2i), x_(2i+1))$ :

$ R(m theta_i) = mat(cos(m theta_i), -sin(m theta_i); sin(m theta_i), cos(m theta_i)) $

où $theta_i = 10000^(-2i / d_k)$ pour $i = 0, ..., d_k/2 - 1$.

Soit $f_q(x_m, m) = R(m Theta) W_q x_m$ et $f_k(x_n, n) = R(n Theta) W_k x_n$,

avec $R(m Theta) = "diag"(R(m theta_1), ..., R(m theta_(d/2)))$.

== Propriété fondamentale

$ q_m^T k_n = (R(m Theta) W_q x_m)^T (R(n Theta) W_k x_n) = x_m^T W_q^T R((n-m) Theta) W_k x_n $

Le score d'attention ne dépend que de la position *relative* $(n-m)$.

*Démonstration :*
$f_q(x_m, m)^T f_k(x_n, n) = (W_q x_m)^T R(m theta)^T R(n theta) (W_k x_n)$
$= (W_q x_m)^T R((n-m) theta) (W_k x_n)$

== Implémentation efficace

Ne pas construire la matrice $R$ explicitement (taille $d_k times d_k$). Appliquer directement :

L'implémentation utilise le "rotate half" trick : on divise le vecteur en deux moitiés et on applique les rotations par paires, pour un coût $O(d)$ au lieu de $O(d^2)$.

== Base de RoPE

La base $10000$ contrôle la résolution fréquentielle :
- Base *faible* → meilleure résolution locale
- Base *élevée* → meilleure généralisation à longue distance

Llama 3 utilise une base de $500000$ pour supporter $128K$ tokens de contexte.

infobox[
  RoPE est le positional encoding *dominant* en 2025.
  Utilisé par : Llama 2/3/4, Mistral, DeepSeek, Gemma, Qwen, GPT-4.
]


#figure(
  image("figures/alibi-attention_e641ea67.png", width: 80%),
  caption: [ALiBi — biais linéaire sur les scores d'attention],
)

= ALiBi (Attention with Linear Biases)

== Principe

Pas de positional encoding dans les embeddings. On ajoute un *biais linéaire* aux scores d'attention :

$ "Attention"(Q, K, V) = "softmax"(frac(Q K^T, sqrt(d_k)) + B) V $

où $B_(i, j) = -m_h dot |i - j|$.

== Pentes par tête

Pour $n$ têtes, les pentes suivent une progression géométrique :

$ m_h = 2^(-8h / (n-1)), quad h in [0, n-1] $

Soit : $[2^(-8/n), 2^(-16/n), ..., 2^(-8)]$.

== Propriétés

*Avantages :*
- Zéro paramètre appris
- Extrapolation naturelle (train short, test long)
- 11% plus rapide (pas d'embedding positionnel)

*Inconvénients :*
- Qualité légèrement inférieure à RoPE à longueur d'entraînement
- Moins flexible (biais linéaire fixe)

== RoPE vs ALiBi

| Critère | RoPE | ALiBi |
|---------|------|-------|
| Type | Rotation de Q,K | Biais additif |
| Paramètres | 0 | 0 |
| Extrapolation | Bonne (base tuning) | Excellente |
| Qualité (train length) | Meilleure | Légèrement inférieure |
| Adoption (~2025) | ~90% des modèles | Marginal (BLOOM, MPT) |


#figure(
  image("figures/rope-embedding_dfdbcfaa.png", width: 80%),
  caption: [Positional encoding relatif de T5],
)

= T5 Relative Position Bias

T5 (Raffel et al., 2019) utilise un biais *appris* basé sur des buckets de distance :

$ b_(i j) = "T5Bias"[min(|i-j|, n_"buckets" - 1)] $

Les buckets sont plus fins pour les petites distances, plus grossiers pour les grandes :
- 32 buckets au total
- Les 8 premiers : distances 0 à 7
- Les 24 restants : distances croissantes logarithmiquement

infobox[
  *Résumé :* RoPE domine aujourd'hui. ALiBi est utile quand l'extrapolation est cruciale (train short, test long). T5 bias est historique mais toujours performant.
]

= RoPE dans les modèles modernes

== Extension de contexte avec RoPE

Techniques pour augmenter la fenêtre de contexte sans ré-entraînement complet :
1. *Base tuning* : augmenter la base de RoPE (ex: $10000 -> 500000$)
2. *Position interpolation* (PI) : diviser les positions par un facteur $s$
3. *NTK-aware scaling* : ajustement non-linéaire des fréquences

== Implémentation

```python
def precompute_rope_theta(dim, max_len, base=10000.0):
    theta = 1.0 / (base ** (torch.arange(0, dim, 2) / dim))
    pos = torch.arange(max_len)
    angles = pos[:, None] * theta[None, :]
    return torch.cos(angles), torch.sin(angles)

def apply_rope(x, cos, sin):
    d = x.shape[-1]
    x_rot = torch.cat([-x[..., d//2:], x[..., :d//2]], dim=-1)
    return x * cos + x_rot * sin
```

#pagebreak()

= Annexe — Exercices

== Exercice 1 : RoPE from scratch

Implémentez RoPE en NumPy.
1. Générez $d=4$, $n=3$ positions aléatoires pour $q$ et $k$
2. Appliquez RoPE avec $theta = [10000^0, 10000^(-2/4)]$
3. Vérifiez la propriété $q_m^T k_n = f(m-n)$

== Exercice 2 : ALiBi

Calculez les biais ALiBi pour $n=4$ têtes et une séquence de 8 tokens.
1. Calculez les pentes $m_h$
2. Générez la matrice $B_(i,j)$ pour chaque tête
3. Comparez avec RoPE sur un exemple simple
