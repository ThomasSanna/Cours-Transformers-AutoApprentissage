// Cours Transformers — Séance 9 : Attention efficace (FlashAttention, GQA, MLA)
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#align(center)[#text(size: 24pt, weight: "bold", "S9 : Attention efficace") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★★], [*Prérequis :* S2, S7])
#pagebreak()

= Le coût de l'attention

L'attention standard nécessite de matérialiser la matrice $S in RR^(N times N)$ des scores.

*Problème :* le backward de l'attention a besoin de $S = Q K^T / sqrt(d_k)$.

*Mémoire :* $S$ prend $O(N^2)$ pour $N$ tokens. Pour GPT-3 avec $N=2048$ : $S$ fait 4 MB par tête × 96 têtes = 384 MB. Pour une séquence de 128K tokens : mémoire explosive.

*Complexité :* $O(N^2 d_k)$ en temps, $O(N^2)$ en mémoire.


#figure(
  image("figures/flashattention_636cd943.png", width: 80%),
  caption: [FlashAttention — tiling du calcul dans la SRAM],
)

= FlashAttention (Dao et al., 2022)

== Principe

Au lieu de calculer $S$ entièrement en VRAM (HBM), on *tile* le calcul en blocs qui tiennent dans la SRAM (cache L1/L2 du GPU).

*Idée :* découper $Q$ et $K$ en blocs de taille $B_c$ et $B_r$, et ne jamais matérialiser $S$ complètement.

== Online Softmax

Le softmax a besoin de $sum_j exp(S_(i j))$, ce qui nécessite de connaître toutes les lignes. Avec tiling, on calcule un softmax *incrémental* :

1. Pour chaque bloc, maintenir $m = max("scores")$, $l = sum exp("scores" - m)$
2. Fusionner les blocs : mettre à jour $m$ et $l$ avec le nouveau bloc
3. Au final : $alpha_(i j) = exp(s_(i j) - m_i) / l_i$

== Tiling

Découpage de $Q$, $K$, $V$ en blocs :
- $Q$ divisé en $T_r = ceil(N / B_r)$ blocs de taille $B_r times d$
- $K$, $V$ divisés en $T_c = ceil(N / B_c)$ blocs de taille $B_c times d$

Pour chaque bloc $Q_i$ :
  Pour chaque bloc $K_j$ :
    1. Charger $Q_i$ et $K_j$ dans SRAM
    2. Calculer $S_(i j) = Q_i K_j^T / sqrt(d)$ (taille $B_r times B_c$)
    3. Online softmax sur $S_(i j)$
    4. Mettre à jour la sortie $O_i$ avec le bloc $V_j$ correspondant

== Complexité

- *HBM reads :* $O(N^2 d / B M)$ où $M$ est la taille SRAM. Sans FlashAttention : $O(N d + N^2)$.
- *Speedup :* 2-4× sur les séquences longues.
- *Mémoire :* $O(N)$ au lieu de $O(N^2)$.

infobox[
  FlashAttention est devenu le standard de facto : Llama 3, Mistral, DeepSeek l'utilisent tous.
  FlashAttention-2 (2023) : 2× plus rapide, meilleur tiling.
  FlashAttention-3 (2024) : support FP8, async.
]


#figure(
  image("figures/grouped-query-attention_5c73e942.webp", width: 80%),
  caption: [Grouped Query Attention — partage de K/V],
)

= GQA — Grouped Query Attention

== Motivation

Dans l'attention multi-tête standard, $n_"heads" = n_"kv-heads"$ (1 groupe KV par tête d'attention).

Dans MHA, le KV-cache = $2 times n_"heads" times d_"head" times L$ par token — le goulot mémoire pour l'inférence.

== Architecture

$"GQA"$ partitionne les têtes de query en $G$ groupes, chaque groupe partage une paire $K, V$ :

$ n_"kv-heads" = n_"heads" / G $

- $G = 1$ : MQA (Multi-Query Attention) — toutes les têtes partagent K, V
- $G = n_("heads")$ : MHA — chaque tête a son K, V
- $G = 4$ (Mixtral, Llama 2 70B) : compromis

== Implémentation

$"Q" : [B, n_"heads", L, d_k]$
$"K" : [B, n_"kv-heads", L, d_k]$ (répété G fois)
$"V" : [B, n_"kv-heads", L, d_v]$ (répété G fois)

#pagebreak()

= MLA — Multi-head Latent Attention (DeepSeek V2/V3)

== Problème

Même avec GQA, le KV-cache domine la mémoire. Pour DeepSeek V2 (236B), le KV-cache serait trop grand.

== Solution

Compresser $K$ et $V$ dans un espace latent :

$ c_t^("KV") = x_t W^("DKV") in RR^(d_c) $ (vecteur latent de dimension $d_c = 512$)
$ K_t = c_t^("KV") W^("UK"), quad V_t = c_t^("KV") W^("UV") $

Le cache ne stocke que $c_t^("KV")$ (512 floats) au lieu de $K_t, V_t$ complets.

== Économie

Pour DeepSeek V2 (236B, $n_"heads" = 128$, $d_"head" = 128$) :
- KV-cache standard : 128 × 128 × 2 = 32768 floats par token
- MLA : 512 floats par token → *64× de compression*
- Résultat : 5% de la mémoire KV-cache

= Comparaison

| Méthode | KV-cache | Qualité | Complexité |
|---------|---------|---------|-----------|
| MHA | $2 n_h d_h L$ | Référence | Standard |
| MQA | $2 d_h L$ | -1% | Triviale |
| GQA | $2 n_"kv" d_h L$ | ~MHA | Simple |
| MLA | $2 d_c L$ | ~MHA | Modérée |

= Exercices

1. *FlashAttention :* Implémentez le forward de l'attention causale avec tiling en Python (sans torch.compile). Vérifiez que les résultats sont identiques au softmax standard.

2. *GQA :* Prenez une implémentation MHA et modifiez-la en GQA avec $G=4$. Mesurez la différence de mémoire KV-cache.

3. *Analyse mémoire :* Pour un modèle 70B avec séquence de 8192 tokens, comparez la mémoire du KV-cache pour MHA (96 têtes), GQA (8 têtes KV), et MLA ($d_c=512$).
