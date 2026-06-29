// Cours Transformers — Séance 15 : Alignment (RLHF, DPO)
// Master IA

#set page(paper: "a4", margin: (x: 2.5cm, y: 2cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt)
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.1")
#let hb(body) = box(width: 100%, fill: luma(245), inset: 12pt, stroke: 0.5pt + luma(180), radius: 4pt, body)
#let infobox(body) = hb([*À retenir.* #body])
#align(center)[#text(size: 24pt, weight: "bold", "S15 : Alignment (RLHF, DPO)") #linebreak() #text(size: 12pt, "Cours Transformers — Master IA")]
#v(1em) #grid(columns: (1fr, 1fr, 1fr), [*Durée :* 3h], [*Difficulté :* ★★★★], [*Prérequis :* S14])
#pagebreak()

= Pourquoi l'Alignment ?

Un modèle fine-tuné sur instructions sait *comment* répondre, mais ne sait pas *quoi* répondre (halls, toxicité, mensonges).

== Objectifs
- Utile (helpful) : répondre correctement
- Honnête (honest) : avouer l'ignorance
- Inoffensif (harmless) : ne pas générer de contenu dangereux

Ce trade-off (Helpful-Honest-Harmless) est le *HHH criteria* (Anthropic).


#figure(
  image("figures/rlhf-pipeline_ed97c661.webp", width: 80%),
  caption: [Pipeline RLHF complet — SFT, Reward Model, PPO],
)

= RLHF — Reinforcement Learning from Human Feedback

== Pipeline

1. *SFT (Supervised Fine-Tuning) :* fine-tuning sur instructions de qualité
2. *Reward Modeling :* entraîner un modèle de récompense à partir de préférences humaines
3. *RL Optimization :* optimiser le politique avec PPO

== Reward Model

On collecte des préférences humaines : $(x, y_w, y_l)$ où $y_w$ est préféré à $y_l$.

$ L_R = - EE_((x, y_w, y_l) ∼ D) [log sigma(r_phi(x, y_w) - r_phi(x, y_l))] $

où $r_phi$ est le reward model (typiquement un LM avec une tête de régression).

== Proximal Policy Optimization (PPO)

$ L_("PPO") = EE_(x, y ∼ pi_theta) [r_phi(x, y)] - beta "KL"(pi_theta || pi_("ref")) $

*KL Penalty :* empêche le modèle de trop s'éloigner du SFT (pour éviter le "reward hacking").

$ beta "KL"(pi_theta || pi_("ref")) = beta sum_t log frac(pi_theta(y_t | x, y_(<t)), pi_("ref")(y_t | x, y_(<t))) $

== Problèmes du RLHF

- Complexe : 3 modèles (SFT, Reward, Policy), instable
- Coûteux : échantillonnage + RL
- Reward hacking : le modèle exploite des faiblesses du reward model


#figure(
  image("figures/dpo-alignment_dc6266bf.png", width: 80%),
  caption: [DPO — optimisation directe des préférences],
)

= DPO — Direct Preference Optimization

== Idée

Éliminer le reward model explicite. Optimiser directement sur les préférences.

$ L_("DPO") = - EE_((x, y_w, y_l) ∼ D) [log sigma(beta log frac(pi_theta(y_w | x), pi_("ref")(y_w | x)) - beta log frac(pi_theta(y_l | x), pi_("ref")(y_l | x)))] $

où $beta$ contrôle l'écart autorisé par rapport au modèle de référence.

== Intuition

$ L_("DPO") $ augmente $pi_theta(y_w | x)$ et diminue $pi_theta(y_l | x)$, avec un terme de régularisation $beta$ qui restreint l'écart à $pi_("ref")$.

== Avantages vs RLHF

| Aspect | RLHF | DPO |
|--------|------|-----|
| Modèles | 3 (SFT + RM + Policy) | 2 (SFT + Policy) |
| Stabilité | Instable (PPO) | Stable |
| Coût | Élevé (échantillonnage) | Faible |
| Performance | Référence | Comparable |
| Scalabilité | Difficile | Facile |

= Évolution récente

== KTO (Kahneman-Tversky Optimization)

$ L_("KTO") = - EE_(x, y) [lambda_y (v(x, y) - z_0)] $

Pas besoin de paires de préférences. Chaque exemple (bon ou mauvais) est traité indépendamment.

== ORPO (Odds Ratio Preference Optimization)

Combine SFT + alignment en une seule étape :

$ L_("ORPO") = L_("SFT") + lambda dot log(1 + frac(pi_theta(y_l), pi_theta(y_w))) $

= Exercices

1. *DPO :* Implémentez la loss DPO. Entraînez sur un petit dataset de préférences (Anthropic HH-RLHF). Comparez avec un modèle entraîné par SFT uniquement.

2. *Analyse :* Pourquoi le terme $beta "KL"$ est-il crucial dans RLHF ? Que se passe-t-il si $beta = 0$ ?

3. *Reward Hacking :* Donnez un exemple concret de reward hacking. Comment DPO le résout-il ?
