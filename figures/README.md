# Figures du Cours Transformers — Master IA

## Correspondance cours → figures

| Cours | Fichiers PNG | Source |
|-------|-------------|--------|
| S1 — Introduction | *(Fletcher : évolution NLP / Transformer timeline)* | — |
| S2 — Attention | `transf_encself.png` `transf_decself.png` `transf_encdecself.png` + Fletcher attention scalée | dvgodoy CC BY 4.0 |
| S3 — Architecture | `full_transformer.png` `stacked_layers.png` `fig01-transformer-original-architecture.png` + Fletcher arch | dvgodoy + Vaswani CC BY-SA |
| S4 — Encoder-Decoder | `enc_both.png` `dec_both.png` `stacked_encdec.png` | dvgodoy CC BY 4.0 |
| S5 — Positional Encoding | `sinusoidal-pe-heatmap.png` `sinusoidal-pe-waves.png` | Généré (matplotlib) |
| S6 — Training | `norm_first.png` `training-curves.png` + Fletcher GPT/BERT/T5 | dvgodoy + généré |
| S7 — Maths | `scaling-laws.png` | Généré (matplotlib) |
| S8 — Architectures modernes | `vit_model.png` `cls_hidden_state.png` `transf_classes.png` `two_cls_embeds.png` | dvgodoy CC BY 4.0 |
| S9 — Positional Encodings avancées | `rope-rotation.png` | Généré (matplotlib) |
| S10 — Normalisation / MoE | `layernorm-vs-rmsnorm.png` `norm_first.png` + Fletcher MoE | dvgodoy + généré |
| S11 — Attention efficace | `flashattention-tiling.png` | Généré (matplotlib) |
| S12 — MoE | *(Fletcher MoE)* | — |
| S13 — PEFT / LoRA | `lora-diagram.png` | Généré (matplotlib) |
| S14 — Instruction Tuning / RLHF | `rlhf-pipeline.png` `rlhf-pretraining.png` `rlhf-reward-model.png` | HF blog (usage académique) |
| S15 — Projet final | *(à définir)* | — |

## Images externes

### De l'article original (Vaswani et al., 2017)
- `fig01-transformer-original-architecture.png` — Architecture encodeur-décodeur
  - Source: Google / arXiv:1706.03762
  - Licence: CC BY-SA 4.0 (Wikimedia Commons)
  - Usage: reproduction autorisée pour travaux journalistiques ou académiques

### De dvgodoy / dl-visuals (CC BY 4.0)
Toutes les images suivantes sont de dvgodoy, publiées sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Fichier | Description |
|---------|-------------|
| `full_transformer.png` | Transformer complet (encodeur + décodeur) |
| `stacked_encdec.png` | Encodeurs et décodeurs empilés |
| `stacked_layers.png` | Couches empilées |
| `sublayer.png` | Sous-couche détaillée (attention + FFN + residual) |
| `transf_encself.png` | Self-attention dans l'encodeur |
| `transf_decself.png` | Self-attention masquée dans le décodeur |
| `transf_encdecself.png` | Cross-attention encodeur-décodeur |
| `norm_first.png` | Pre-LN vs Post-Layer Normalization |
| `enc_both.png` | Bloc encodeur complet |
| `dec_both.png` | Bloc décodeur complet |
| `vit_model.png` | Vision Transformer (ViT) |
| `cls_hidden_state.png` | CLS token hidden state |
| `transf_classes.png` | Variantes de Transformer |
| `two_cls_embeds.png` | Deux embeddings CLS |

### Du blog HuggingFace (RLHF)
- `rlhf-pipeline.png` — Pipeline RLHF complet (SFT → RM → PPO)
- `rlhf-pretraining.png` — Pré-entraînement LM
- `rlhf-reward-model.png` — Entraînement du reward model
  - Source: [HuggingFace Blog - Illustrating RLHF](https://huggingface.co/blog/rlhf)
  - Usage: usage académique / blog

## Diagrammes générés (matplotlib)
Tous les diagrammes suivants ont été générés avec matplotlib pour ce cours :
- `sinusoidal-pe-heatmap.png` — Heatmap du PE sinusoïdal
- `sinusoidal-pe-waves.png` — Ondes sinusoïdales par dimension
- `flashattention-tiling.png` — Concept de tuilage FlashAttention
- `rope-rotation.png` — Rotation RoPE des paires de dimensions
- `scaling-laws.png` — Scaling Laws (loss vs paramètres)
- `training-curves.png` — Courbes d'entraînement typiques
- `lora-diagram.png` — Adaptation bas-rang (LoRA)

## Diagrammes Fletcher (intégrés dans les .typ)
- S2 : Attention scalée (Q → MatMul → Scale → Softmax → Output)
- S3 : Architecture encodeur-décodeur avec cross-attention
- S6 : Comparaison GPT / BERT / T5
- S10 : Mixture of Experts (routeur + experts)

## Attribution recommandée
- Google / Vaswani et al. pour les figures du papier original
- dvgodoy / dl-visuals pour les diagrammes d'architecture
- HuggingFace pour les diagrammes RLHF
