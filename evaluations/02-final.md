# Examen Final — Transformers (Séances 9-16)
**Master IA** | Durée : 3h | Documents autorisés : notes de cours

## Partie A — Questions courtes (6 points)

1. **S9** (1 pt) : Quelle est l'innovation clé de FlashAttention qui permet de réduire la mémoire de O(N²) à O(N) ?

2. **S10** (1 pt) : Pourquoi ajoute-t-on une loss auxiliaire de load balancing dans les MoE ?

3. **S11** (1 pt) : Quelle est la différence entre les lois de scaling de Kaplan et Chinchilla concernant l'allocation optimale du compute ?

4. **S12** (1 pt) : Pourquoi initialise-t-on B=0 et A aléatoire dans LoRA ?

5. **S14** (1 pt) : Comparez DPO et RLHF en une phrase : quel composant DPO élimine-t-il et comment ?

6. **S15** (1 pt) : Que signifie le sigle HHH dans le contexte de l'alignement des modèles de langage ?

## Partie B — Problème (6 points)

**Sujet : Estimation du coût d'entraînement d'un MoE**

On veut entraîner un modèle MoE avec les spécifications suivantes :
- 64 experts, routage top-2
- Chaque expert a la même architecture : d_model=4096, d_ff=14336, 32 têtes d'attention, 40 couches
- Taille du vocabulaire : 128000 tokens
- Contexte max : 8192 tokens
- Données d'entraînement : 3T tokens

1. (1 pt) Calculez le nombre de paramètres d'un expert (couche Transformer complète : attention + FFN). N'oubliez pas les embeddings et la tête de langage.

2. (1 pt) Calculez le nombre total de paramètres du modèle (en supposant que les couches denses sont alternées avec les couches MoE toutes les 2 couches).

3. (1 pt) Calculez le nombre de paramètres actifs par token.

4. (1 pt) En utilisant la formule C = 6ND, estimez le compute total d'entraînement en FLOPs.

5. (1 pt) Si on utilise des GPU H100 (1979 TFLOPs/s en FP16), combien de jours d'entraînement sont nécessaires en supposant une utilisation à 45% ?

6. (1 pt) Comparez avec un modèle dense de même nombre de paramètres *actifs* — quel est le gain en FLOPs ? Et en mémoire ?

## Partie C — Design (8 points)

**Sujet : Conception d'un modèle pour une startup**

Une startup veut créer un assistant de code (type GitHub Copilot) spécialisé en Python. Contraintes :
- Doit tourner sur un seul GPU (24 GB VRAM)
- Contexte de 8192 tokens
- Génération rapide (< 100ms par token)
- Doit être fine-tunable sur le code interne de l'entreprise (100K fichiers)

1. **Architecture** (3 pts) : Proposez une architecture (decoder-only ? encoder-decoder ? Taille ? Nombre de couches ?). Justifiez chaque choix.

2. **Positional encoding** (1 pt) : Quel positional encoding choisissez-vous et pourquoi ?

3. **Efficacité** (2 pts) : Quelles techniques d'attention efficace utilisez-vous (FlashAttention ? GQA ? MQA ? MLA ?) pour respecter la contrainte mémoire ?

4. **Fine-tuning** (1 pt) : Proposez une stratégie de fine-tuning qui minimise la mémoire tout en s'adaptant au code spécifique de l'entreprise.

5. **Évaluation** (1 pt) : Comment évaluez-vous la qualité de votre assistant de code ? Proposez 3 métriques.
