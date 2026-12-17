import json
from pathlib import Path

import chromadb

CHROMA_DIR = Path("data/chroma")
OUT_PATH = Path("eval/eval_set.json")

# (question, filename_substring, exact_phrase_to_locate_page)
SEED_QUERIES = [
    # --- 10 NIST AI RMF Questions ---
    (
        "What are the four core functions of the NIST AI RMF?",
        "nist",
        "GOVERN, MAP, MEASURE, and MANAGE",
    ),
    ("How does NIST AI RMF define risk tolerance?", "nist", "readiness to bear the risk"),
    (
        "What are the seven characteristics of trustworthy AI in NIST AI RMF?",
        "nist",
        "Valid and Reliable",
    ),
    ("What is the purpose of the GOVERN function in NIST AI RMF?", "nist", "GOVERN"),
    ("What is the purpose of the MAP function in NIST AI RMF?", "nist", "MAP"),
    ("What is the purpose of the MEASURE function in NIST AI RMF?", "nist", "MEASURE"),
    ("What is the purpose of the MANAGE function in NIST AI RMF?", "nist", "MANAGE"),
    (
        "How does NIST AI RMF define accountability and transparency?",
        "nist",
        "Accountable and Transparent",
    ),
    ("What is TEVV in the NIST AI RMF?", "nist", "TEVV"),
    ("How does NIST AI RMF describe socio-technical systems?", "nist", "socio-technical"),
    # --- 10 AWS Well-Architected Framework Control-Code Questions ---
    (
        "What does COST02-BP02 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "COST02-BP02",
    ),
    (
        "What does SEC08-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "SEC08-BP01",
    ),
    (
        "What does REL04-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "REL04-BP01",
    ),
    (
        "What does OPS01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "OPS01-BP01",
    ),
    (
        "What does PERF01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "PERF01-BP01",
    ),
    (
        "What does SUS01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "SUS01-BP01",
    ),
    (
        "What does SEC01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "SEC01-BP01",
    ),
    (
        "What does REL01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "REL01-BP01",
    ),
    (
        "What does COST01-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "COST01-BP01",
    ),
    (
        "What does OPS05-BP01 recommend in the AWS Well-Architected Framework?",
        "wellarchitected",
        "OPS05-BP01",
    ),
]

OUT_OF_DOMAIN = [
    "How does Python's Global Interpreter Lock (GIL) affect multithreading?",
    "What is the difference between a Kubernetes Deployment and a StatefulSet?",
    "How do you write a recursive CTE in PostgreSQL?",
    "What are the main differences between TCP and UDP?",
    "Who won the FIFA World Cup in 2022?",
]


def main() -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.list_collections()[0]
    data = collection.get(include=["documents", "metadatas"])
    docs = data["documents"] or []
    metas = data["metadatas"] or []

    dataset = []
    for question, file_hint, phrase in SEED_QUERIES:
        matches = []
        for text, meta in zip(docs, metas, strict=False):
            fname = str(meta.get("filename", ""))
            if file_hint in fname.lower() and phrase.lower() in text.lower():
                # Skip short Table-of-Contents lines when longer body chunks exist
                matches.append((len(text), fname, int(meta["page"])))

        if not matches:
            print(f"[SKIP] Phrase not found in ChromaDB: {phrase!r}")
            continue

        # Prefer the longest chunk containing the phrase (usually the main section, not TOC)
        matches.sort(reverse=True)
        _, filename, page = matches[0]
        dataset.append(
            {
                "question": question,
                "answerable": True,
                "expected_filename": filename,
                "expected_page": page,
            }
        )

    for question in OUT_OF_DOMAIN:
        dataset.append(
            {
                "question": question,
                "answerable": False,
                "expected_filename": None,
                "expected_page": None,
            }
        )

    OUT_PATH.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    print(f"Wrote {len(dataset)} verified questions to {OUT_PATH}")


if __name__ == "__main__":
    main()
