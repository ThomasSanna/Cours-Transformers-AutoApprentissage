# Examen Mi-Parcours — Transformers (Séances 1-8)
**Master IA** | Durée : 2h | Documents autorisés : notes de cours

## Partie A — Questions courtes (6 points)

Répondez en 2-3 phrases maximum.

1. **S1** (1 pt) : Pourquoi les RNNs souffrent-ils du vanishing gradient, et comment les LSTM le résolvent-ils partiellement ?

2. **S2** (1 pt) : Dans l'attention multi-tête, pourquoi divise-t-on les scores par √d_k ?

3. **S3** (1 pt) : Quelle est la différence entre un positional encoding sinusoïdal et un positional encoding appris ?

4. **S5** (1 pt) : Donnez la formule du gradient de la loss cross-entropy par rapport aux logits d'entrée du softmax. Expliquez pourquoi elle est simple.

5. **S6** (1 pt) : Quel type de masque utilise BERT (MLM) et pourquoi cela permet-il une compréhension bidirectionnelle ?

6. **S8** (1 pt) : Pourquoi Pre-RMSNorm est-elle préférée à Post-LayerNorm dans les modèles modernes ?

## Partie B — Problème (6 points)

**Sujet : Calcul du gradient de l'attention**

On considère une couche d'attention simple (une seule tête) :
$$O = A V \quad \text{où} \quad A = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right)$$

On note $S = Q K^T / \sqrt{d_k}$ et $A = \text{softmax}(S)$.

1. (1 pt) Donnez les dimensions de $Q, K, V, S, A, O$ si le batch est 1 et la séquence de longueur $N$.

2. (1 pt) Sachant que $dO$ est le gradient de la loss par rapport à $O$, exprimez $dV$ en fonction de $A$ et $dO$.

3. (1 pt) Exprimez $dS$ en fonction de $A$ et $dO$, $V$.

4. (2 pts) Le gradient du softmax est $dS_i = A_i \cdot (dA_i - \sum_j A_j dA_j)$ où $dA = dO \cdot V^T$. Déduisez $dQ$ et $dK$.

5. (1 pt) Quelle serait la mémoire nécessaire pour stocker $S$ si $N = 2048$ et $d_k = 64$ en float32 ?

## Partie C — Analyse (8 points)

**Sujet : Comparaison d'architectures**

On vous donne trois modèles pré-entraînés :

- **Modèle A** : Encoder-only (BERT-base, 12 couches, 768 hidden)
- **Modèle B** : Decoder-only (GPT-2 small, 12 couches, 768 hidden)
- **Modèle C** : Encoder-decoder (T5-base, 12 couches encodeur + 12 couches décodeur)

1. (2 pts) Pour chaque modèle, dites quel type de masque d'attention est utilisé et pourquoi.

2. (2 pts) Vous devez faire une tâche de classification de sentiments. Quel modèle choisissez-vous ? Pourquoi ?

3. (2 pts) Vous devez faire de la génération de texte. Quel modèle choisissez-vous ? Pourquoi ?

4. (1 pt) Pour la traduction, quel est le meilleur choix et pourquoi ?

5. (1 pt) Estimez le nombre de paramètres du Modèle C sachant que chaque couche contient : attention (4 matrices d_model × d_model) + FFN (d_model × d_ff × 2) avec d_ff = 3072. Incluez les embeddings (vocab=32000) et les biais. Justifiez.
