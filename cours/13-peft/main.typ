// Cours Transformers — Séance 14 : Instruction Tuning
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#align(center)[#text(size: 24pt, weight: "bold", "S14 : Instruction Tuning") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★], [*Prérequis :* S13])
#pagebreak()

= Des modèles de base aux assistants

Un modèle pré-entraîné (base model) sait compléter du texte mais ne suit pas les instructions.

*Problème :* distribution mismatch. Le pré-entraînement est sur du texte Internet générique. L'inférence en assistant demande un comportement conversationnel.

*Solution :* fine-tuner sur des paires (instruction, réponse) — Instruction Tuning.


#figure(
  image("figures/instruction-tuning_f3d80bf1.png", width: 80%),
  caption: [Pipeline d'instruction tuning],
)

= Datasets


#figure(
  image("figures/self-instruct_4aa6acda.jpg", width: 80%),
  caption: [Self-Instruct — génération de datasets d'instructions],
)

== Datasets synthétiques (Self-Instruct)

1. Prompt : générer N tâches d'instruction diverses
2. Prompt : générer une réponse pour chaque tâche
3. Filtrer (similarité, qualité)

*Evolution :*
- Alpaca (52K instructions, GPT-3.5) — premier dataset instruction
- Self-Instruct (Wang et al., 2023)
- Evol-Instruct (WizardLM) — amélioration itérative des instructions
- Dolly, OpenAssistant, ShareGPT

== Qualité vs Quantité

*Résultat clé (Zhou et al., 2023) :* 1000 instructions de haute qualité > 50K instructions bruitées.

LIMA : 1000 exemples soigneusement sélectionnés → performance compétitive avec GPT-3.5.

= Format des données

Format standard (conversation) :

```json
{
  "messages": [
    {"role": "system", "content": "Tu es un assistant utile."},
    {"role": "user", "content": "Explique la différence entre MoE et Dense."},
    {"role": "assistant", "content": "Un modèle MoE utilise plusieurs experts..."}
  ]
}
```

Format ChatML, Llama, Mistral : variantes du même template.

= Entraînement

== Loss

$ L = - sum_(t=1)^T log P(y_t | x, y_(<t)) $

*Masquage :* on ne calcule la loss que sur les tokens de la *réponse*, pas sur le prompt.

== Multi-turn

Dans un échange multi-tour, on *concatène* les tours et on masque la loss sur tous les tours précédents.

infobox[
  *Padding et attention mask :* dans un batch de conversations de longueurs différentes, il faut pad "par la gauche" (left-pad) pour que les tokens de prédiction soient alignés à droite.
]

= Évaluation

Loss sur l'évaluation ? Insuffisante (5% mieux → GPT-4 vs Llama 2 70B).

*Benchmarks modernes :*
- MT-Bench (GPT-4 comme juge, multi-tour)
- AlpacaEval (Win Rate vs GPT-4)
- Chatbot Arena (ELO ratings, humains)

= Exercice

1. Téléchargez un dataset instruction (Alpaca ou OpenAssistant).
2. Fine-tunez un petit LLM (Gemma 2B) sur les instructions avec LoRA.
3. Évaluez qualitativement 50 réponses générées avant/après fine-tuning.
4. Comparez MT-Bench vs perplexité — les deux mesures sont-elles corrélées ?
