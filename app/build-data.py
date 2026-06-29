#!/usr/bin/env python3
"""Build app/data.json: course metadata + QCM content from YAML."""
import yaml, json, os
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent

QCM_DIR = ROOT / "qcm"
COURS_DIR = ROOT / "cours"
TP_DIR = ROOT / "tp"
EXOS_DIR = ROOT / "exos"

# ── Actual session data (verified from Typst file headers) ─────────────
# Format: (session, title, course_dir, tp_subdir, qcm_file, exos_subdir)
SESSIONS = [
    (1,  "Des RNNs à l'Attention",
         "01-introduction",              "01-rnn-limits/tp01.ipynb",
         "01-introduction.yaml",         None),
    (2,  "L'Architecture Transformer Originale",
         "02-attention",                 "02-attention-from-scratch/tp02.ipynb",
         "02-attention.yaml",            None),
    (3,  "Positional Encoding & Décodage",
         "03-transformer-arch",          "03-positional-encoding/tp03.ipynb",
         "03-positional-encoding.yaml",  None),
    (4,  "Entraînement des Transformers",
         "04-encoder-decoder",           "04-training/tp04.ipynb",
         "04-training.yaml",             None),
    (5,  "Mathématiques Fondamentales",
         "05-positional-encoding",       "05-maths-backprop/tp05.ipynb",
         "05-maths.yaml",                "exos/05-maths/"),
    (6,  "Decoder-Only, Encoder-Only, T5",
         "06-training",                  "06-gpt-decoder/tp06.ipynb",
         "06-architectures.yaml",        None),
    (7,  "Positional Encodings Avancés",
         "07-maths",                     "07-rope-alibi/tp07.ipynb",
         "07-positional-encodings.yaml", "exos/07-rope/"),
    (8,  "Normalization & Architecture Variants",
         "08-architectures-modernes",    "08-normalization/tp08.ipynb",
         "08-normalization.yaml",        None),
    (9,  "Attention efficace (FlashAttention, GQA, MLA)",
         "09-positional-encodings-avances", "09-flashattention/tp09.ipynb",
         "09-attention-efficace.yaml",   None),
    (10, "GPT-2 from scratch (100% TP)",  # 100% hands-on — no PDF, uses standalone notebooks
         None,                            None,
         None,                            None),
    (11, "Mixture of Experts (MoE)",
         "10-normalization-variants",    "10-moe/tp10.ipynb",
         "10-moe.yaml",                  None),
    (12, "Scaling Laws",
         "11-attention-efficace",        "11-scaling/tp11.ipynb",
         "11-scaling.yaml",              "exos/12-scaling/"),
    (13, "Fine-tuning Efficace (LoRA, PEFT)",
         "12-moe",                       "12-lora/tp12.ipynb",
         "12-lora.yaml",                 None),
    (14, "Instruction Tuning",
         "13-peft",                      "13-instruction-tuning/tp13.ipynb",
         "13-instruction-tuning.yaml",   None),
    (15, "Alignment (RLHF, DPO)",
         "14-instruction-tuning",        "14-dpo/tp14.ipynb",
         "14-alignment.yaml",            None),
    (16, "Projet Final",
         "15-projet-final",              None,
         None,                           None),
]

# ── README blocks for dashboard grouping ──────────────────────────────
BLOCKS = [
    ("Bloc I — Fondations",             1, 4),
    ("Bloc Maths",                      5, 5),
    ("Bloc II — Architectures modernes", 6, 9),
    ("Bloc III — Efficacité & Scaling", 10, 12),
    ("Bloc IV — Pratique & Alignment",  13, 15),
    ("Bloc V — Projet",                 16, 16),
]


def load_qcm(filename):
    if not filename:
        return None
    path = QCM_DIR / filename
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not data:
        return None
    questions = []
    for q in data.get("questions", []):
        questions.append({
            "id": q["id"],
            "q": q["question"],
            "options": q["options"],
            "answer": q["answer"],
            "explanation": q["explanation"],
            "difficulty": q.get("difficulty", "moyen"),
        })
    return {"module": data.get("module", ""), "questions": questions}


def check_pdf_exists(course_dir):
    if not course_dir:
        return False
    return (COURS_DIR / course_dir / "main.pdf").exists()


def check_tp_exists(tp):
    if not tp:
        return False
    return (TP_DIR / tp).exists()


def check_exos_nonempty(exos):
    if not exos:
        return False
    path = ROOT / exos
    return path.exists() and any(path.iterdir())


def main():
    result = {"courses": [], "blocks": []}
    total_q = 0

    for sess_num, title, course_dir, tp_subdir, qcm_file, exos_subdir in SESSIONS:
        cid = f"s{sess_num:02d}"
        qcm_data = load_qcm(qcm_file)

        entry = {
            "id": cid,
            "session": sess_num,
            "title": title,
            "hasPdf": check_pdf_exists(course_dir),
            "pdfPath": f"cours/{course_dir}/main.pdf" if course_dir else None,
            "hasTp": check_tp_exists(tp_subdir),
            "tpPath": f"tp/{tp_subdir}" if tp_subdir else None,
            "hasExos": check_exos_nonempty(exos_subdir),
            "exosPath": exos_subdir,
            "hasQcm": qcm_data is not None,
            "qcmModule": qcm_data["module"] if qcm_data else None,
            "questions": qcm_data["questions"] if qcm_data else [],
            "qcmCount": len(qcm_data["questions"]) if qcm_data else 0,
        }
        result["courses"].append(entry)
        if qcm_data:
            total_q += len(qcm_data["questions"])

    # Build block metadata
    for label, lo, hi in BLOCKS:
        result["blocks"].append({
            "label": label,
            "sessionStart": lo,
            "sessionEnd": hi,
        })

    result["totalQcmQuestions"] = total_q
    result["totalCourses"] = len(SESSIONS)

    out_path = HERE / "data.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"[OK] Generated {out_path}")
    print(f"  {result['totalCourses']} sessions, {len(result['blocks'])} blocks, {total_q} QCM questions")


if __name__ == "__main__":
    main()
