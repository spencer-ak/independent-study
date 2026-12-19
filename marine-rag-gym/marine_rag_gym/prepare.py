"""Rebuild domain data offline from the pinned, attributed upstream release."""

import csv
import hashlib
import json
from pathlib import Path

from .integrations import write_exports

ROOT = Path(__file__).resolve().parents[1]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def canonical(text):
    return " ".join(text.casefold().split()).rstrip(" ?")


def prepare(root=ROOT):
    data = root / "data"
    source = data / "source"
    manifest = json.loads((data / "manifest.json").read_text())
    for download in manifest["downloads"]:
        actual = hashlib.sha256((root / download["local_path"]).read_bytes()).hexdigest()
        if actual != download["sha256"]:
            raise ValueError(f"Upstream source changed: {download['local_path']}")
    contexts = json.loads((source / "data_with_answer_and_contexts_cleaned.json").read_text())
    if len({len(v) for v in contexts.values()}) != 1:
        raise ValueError("Released context columns have different lengths")
    context_url = next(d["url"] for d in manifest["downloads"] if d["upstream_path"].endswith(".json"))
    passages, related = {}, {}
    for question, retrieved in zip(contexts["question"], contexts["contexts"]):
        ids = []
        for raw in retrieved:
            content = " ".join(raw.split())
            if not content:
                continue
            doc_id = "passage-" + hashlib.sha256(content.encode()).hexdigest()[:12]
            passages.setdefault(doc_id, {
                "id": doc_id, "title": "MarineChat released retrieved passage", "contents": content,
                "source_url": context_url, "source_kind": "published_retrieved_context",
                "source_date": "not established", "review_status": "unreviewed",
            })
            ids.append(doc_id)
        related[canonical(question)] = ids
    with (source / "questions_ground_truths_25.csv").open(encoding="utf-8-sig") as handle:
        released = list(csv.DictReader(handle))
    references = [{
        "id": f"released-{index + 1:03d}", "question": item["Question"],
        "reference_answers": [item["ground_truths"]],
        "candidate_passage_ids": related.get(canonical(item["Question"]), []),
        "review_status": "unreviewed", "split": "development_reference", "training_eligible": False,
    } for index, item in enumerate(released)]

    # These narrow values were checked against the quoted released passages.
    # They test the software and reward wiring; they are not a train/test split.
    specifications = [
        ("imperia-channels", "Which VHF channels are listed for the Imperia harbormaster in the supplied snapshot?",
         ["12 and 16", "12, 16", "VHF channels 12 and 16"], "passage-b64e84acbd49",
         "Imperia—Contact Information Harbormaster VHF VHF channels 12 and 16"),
        ("ischia-channels", "Which VHF channels are listed under Port for Porto d’Ischia in the supplied snapshot?",
         ["13 and 16", "13, 16", "VHF channels 13 and 16"], "passage-84101b1ac6da",
         "Porto d’Ischia—Contact Information Port VHF VHF channels 13 and 16"),
        ("marconi-entrance", "Which two places bound the entrance to Golfo Marconi in the supplied snapshot?",
         ["Punta di Portofino and Chiavari", "Chiavari and Punta di Portofino"], "passage-cd21a19db194",
         "is entered be- tween Punta di Portofino and Chiavari"),
        ("marconi-head", "Which town is at the head of Golfo Marconi in the supplied snapshot?",
         ["Rapallo"], "passage-cd21a19db194", "It extends 2.7 miles NNW to Rapallo, at the head"),
    ]
    tasks = []
    for suffix, question, aliases, doc_id, quote in specifications:
        if quote not in passages[doc_id]["contents"]:
            raise ValueError(f"Checked evidence no longer matches for {suffix}")
        tasks.append({
            "id": "smoke-" + suffix, "question": question, "answerable": True,
            "accepted_answers": aliases, "supporting_passage_ids": [doc_id],
            "evidence": [{"passage_id": doc_id, "quote": quote}],
            "review_status": "checked_against_released_snapshot", "split": "smoke", "training_eligible": False,
        })
    # Absence is checked only for this tiny, closed snapshot, not for the world.
    if any("price" in p["contents"].casefold() for p in passages.values()):
        raise ValueError("Review the unanswerable fuel-price example after changing the corpus")
    tasks.append({
        "id": "smoke-imperia-fuel-price",
        "question": "Does the supplied snapshot state the 2026 diesel price per liter at Imperia? Answer with that price or abstain if it is missing.",
        "answerable": False, "accepted_answers": [], "supporting_passage_ids": [], "evidence": [],
        "review_status": "checked_against_released_snapshot", "split": "smoke", "training_eligible": False,
    })
    write_jsonl(data / "corpus.jsonl", list(passages.values()))
    write_jsonl(data / "released_questions.jsonl", references)
    write_jsonl(data / "checked_smoke_tasks.jsonl", tasks)
    write_exports(root / "exports", tasks, list(passages.values()))
    manifest.update(released_question_count=len(references), context_question_count=len(contexts["question"]),
                    unique_passage_count=len(passages), checked_smoke_task_count=len(tasks), training_eligible_task_count=0)
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"released_questions": len(references), "unique_passages": len(passages), "checked_smoke_tasks": len(tasks), "training_tasks": 0}


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
