#!/usr/bin/env python3
"""
Build QA4RE-style multiple-choice relation extraction benchmark items from BioRED BioC JSON.

Each output item contains:
- context (abstract text)
- target entity pair (e1, e2)
- 4 choices (1 gold relation + 3 eligible negatives)
- answer index
- optional prompt string ready for LLM inference
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


TYPE_NORMALIZATION = {
    "GeneOrGeneProduct": "Gene",
    "ChemicalEntity": "Chemical",
    "DiseaseOrPhenotypicFeature": "Disease",
    "SequenceVariant": "Variant",
    "OrganismTaxon": "Species",
    "CellLine": "CellLine"
}

RELATION_TEMPLATES = {
    "Association": "{E1} is associated with {E2}.",
    "Positive_Correlation": "{E1} is positively correlated with {E2}.",
    "Negative_Correlation": "{E1} is negatively correlated with {E2}.",
    "Bind": "{E1} binds with {E2}.",
    "Comparison": "{E1} is compared with {E2}.",
    "Cotreatment": "{E1} is used as a co-treatment with {E2}.",
    "Drug_Interaction": "{E1} interacts with {E2}.",
    "Conversion": "{E1} is converted to/from {E2}.",
    "Cause": "{E1} causes {E2}.",
}

# Matches the relation compatibility provided in the prompt, using normalized types.
DEFAULT_ALLOWED_RELATIONS = {
    ("Gene", "Gene"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Bind",
        "Association",
    },
    ("Chemical", "Gene"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Bind",
        "Association",
    },
    ("Chemical", "Variant"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Association",
    },
    ("Disease", "Gene"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Association",
    },
    ("Disease", "Variant"): {
        "Cause",
        "Association",
    },
    ("Chemical", "Disease"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Association",
    },
    ("Chemical", "Chemical"): {
        "Positive_Correlation",
        "Negative_Correlation",
        "Cotreatment",
        "Drug_Interaction",
        "Comparison",
        "Association",
        "Conversion",
    },
}


@dataclass
class EntityConcept:
    concept_id: str
    norm_type: str
    raw_types: Set[str]
    mentions: Counter

    @property
    def display_name(self) -> str:
        # Prefer most frequent surface form, tie-break by shortest.
        if not self.mentions:
            return self.concept_id
        max_freq = max(self.mentions.values())
        candidates = [m for m, c in self.mentions.items() if c == max_freq]
        return sorted(candidates, key=lambda x: (len(x), x))[0]


def normalize_type(raw_type: Optional[str]) -> Optional[str]:
    return TYPE_NORMALIZATION.get(raw_type or "")


def expand_concept_ids(identifier: str) -> List[str]:
    """
    Handle BioRED annotations where one mention may carry multiple IDs, e.g. "17390,17395".
    We keep the original token and also split by comma so relations can match either form.
    """
    raw = (identifier or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    ordered_unique = []
    for cid in [raw] + parts:
        if cid not in ordered_unique:
            ordered_unique.append(cid)
    return ordered_unique


def canonical_pair(entity1: str, entity2: str) -> Tuple[str, str]:
    return tuple(sorted((entity1, entity2)))


def infer_allowed_relations_from_file(train_path: Path) -> Dict[Tuple[str, str], Set[str]]:
    with train_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    allowed: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for doc in data.get("documents", []):
        concepts = collect_concepts(doc)
        concept_type = {cid: c.norm_type for cid, c in concepts.items()}
        for rel in doc.get("relations", []):
            infons = rel.get("infons", {})
            e1 = infons.get("entity1")
            e2 = infons.get("entity2")
            rtype = infons.get("type")
            if not e1 or not e2 or not rtype:
                continue
            t1 = concept_type.get(e1)
            t2 = concept_type.get(e2)
            if not t1 or not t2:
                continue
            allowed[tuple(sorted((t1, t2)))].add(rtype)
    return dict(allowed)


def collect_concepts(doc: dict) -> Dict[str, EntityConcept]:
    concepts: Dict[str, EntityConcept] = {}
    for passage in doc.get("passages", []):
        for ann in passage.get("annotations", []):
            infons = ann.get("infons", {})
            concept_id = infons.get("identifier")
            raw_type = infons.get("type")
            mention = ann.get("text")
            if not concept_id or not raw_type:
                continue
            norm_type = normalize_type(raw_type)
            if not norm_type:
                continue
            for cid in expand_concept_ids(concept_id):
                if cid not in concepts:
                    concepts[cid] = EntityConcept(
                        concept_id=cid,
                    norm_type=norm_type,
                    raw_types=set(),
                    mentions=Counter(),
                )
                concepts[cid].raw_types.add(raw_type)
                if mention:
                        concepts[cid].mentions[mention] += 1
    return concepts


def collect_context(doc: dict) -> str:
    passages = sorted(doc.get("passages", []), key=lambda x: x.get("offset", 0))
    texts = [p.get("text", "").strip() for p in passages if p.get("text")]
    return " ".join([t for t in texts if t]).strip()


def collect_pair_relations(doc: dict) -> Dict[Tuple[str, str], Set[str]]:
    pair_to_rels: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for rel in doc.get("relations", []):
        infons = rel.get("infons", {})
        e1 = infons.get("entity1")
        e2 = infons.get("entity2")
        rtype = infons.get("type")
        if not e1 or not e2 or not rtype:
            continue
        pair_to_rels[canonical_pair(e1, e2)].add(rtype)
    return pair_to_rels


def relation_option_text(relation: str, e1_name: str, e2_name: str) -> str:
    template = RELATION_TEMPLATES.get(relation, "{E1} has relation '" + relation + "' with {E2}.")
    return template.format(E1=e1_name, E2=e2_name)


def relation_option_text_by_style(relation: str, e1_name: str, e2_name: str, choice_style: str) -> str:
    if choice_style in {"label", "label_set"}:
        return relation
    return relation_option_text(relation, e1_name, e2_name)


def build_prompt(context: str, e1_name: str, e2_name: str, options: Sequence[str], choice_style: str) -> str:
    letters = ["A", "B", "C", "D"]
    if choice_style in {"label", "label_set"}:
        question = f"Question: Which relation label best describes the relation between {e1_name} and {e2_name} in the abstract?"
    else:
        question = f"Question: Which option best describes the relation between {e1_name} and {e2_name} as stated in the abstract?"
    lines = [
        f"Context: {context}",
        f'Entities: E1: "{e1_name}", E2: "{e2_name}"',
        question,
    ]
    if choice_style == "label_set":
        relation_set = ", ".join(options)
        lines.append(f"Candidate relations: {{{relation_set}}}")
        lines.append("Answer: (output one relation label from the candidate set)")
    else:
        lines.extend([f"{letters[i]}. {opt}" for i, opt in enumerate(options)])
        lines.append("Answer: (A/B/C/D only)")
    return "\n".join(lines)


def sample_icl_examples(items: List[dict], k: int, rng: random.Random) -> List[List[dict]]:
    if k <= 0:
        return [[] for _ in items]
    all_indices = list(range(len(items)))
    output: List[List[dict]] = []
    for i in range(len(items)):
        candidates = [j for j in all_indices if j != i]
        if not candidates:
            output.append([])
            continue
        chosen = rng.sample(candidates, k=min(k, len(candidates)))
        demos = []
        for idx in chosen:
            item = items[idx]
            demos.append(
                {
                    "doc_id": item["doc_id"],
                    "entity1": item["entity1"],
                    "entity2": item["entity2"],
                    "choices": item["choices"],
                    "answer_index": item["answer_index"],
                    "answer_label": item["answer_label"],
                    "gold_relation": item["gold_relation"],
                }
            )
        output.append(demos)
    return output


def build_items(
    data: dict,
    allowed_relations: Dict[Tuple[str, str], Set[str]],
    negatives_per_question: int,
    seed: int,
    skip_multilabel_pairs: bool,
    choice_style: str,
) -> Tuple[List[dict], Dict[str, int]]:
    rng = random.Random(seed)
    stats = Counter()
    items: List[dict] = []

    for doc in data.get("documents", []):
        stats["docs_seen"] += 1
        doc_id = doc.get("id")
        context = collect_context(doc)
        concepts = collect_concepts(doc)
        pair_to_rels = collect_pair_relations(doc)

        for pair, gold_set in pair_to_rels.items():
            stats["candidate_pairs"] += 1
            if skip_multilabel_pairs and len(gold_set) > 1:
                stats["skipped_multilabel_pair"] += 1
                continue

            e1_id, e2_id = pair
            c1 = concepts.get(e1_id)
            c2 = concepts.get(e2_id)
            if not c1 or not c2:
                print(f"Skipping pair {pair} because of missing entity type")
                stats["skipped_missing_entity_type"] += 1
                continue

            pair_type = tuple(sorted((c1.norm_type, c2.norm_type)))
            eligible = allowed_relations.get(pair_type, set())
            if not eligible:
                stats["skipped_no_allowed_relation_set"] += 1
                continue

            for gold_relation in sorted(gold_set):
                if gold_relation not in RELATION_TEMPLATES:
                    stats["skipped_unknown_template"] += 1
                    continue
                negative_pool = sorted(list(eligible - gold_set))
                if len(negative_pool) < negatives_per_question:
                    stats["skipped_insufficient_negatives"] += 1
                    continue

                negatives = rng.sample(negative_pool, negatives_per_question)
                candidate_relations = negatives + [gold_relation]
                rng.shuffle(candidate_relations)
                answer_index = candidate_relations.index(gold_relation)
                answer_label = "ABCD"[answer_index]

                e1_name = c1.display_name
                e2_name = c2.display_name
                options = [
                    relation_option_text_by_style(
                        r,
                        e1_name,
                        e2_name,
                        choice_style=choice_style,
                    )
                    for r in candidate_relations
                ]
                prompt = build_prompt(context, e1_name, e2_name, options, choice_style=choice_style)

                novelty_values = []
                for rel in doc.get("relations", []):
                    infons = rel.get("infons", {})
                    p = canonical_pair(infons.get("entity1", ""), infons.get("entity2", ""))
                    if p == pair and infons.get("type") == gold_relation:
                        nov = infons.get("novel")
                        if nov:
                            novelty_values.append(nov)

                item = {
                    "doc_id": doc_id,
                    "context": context,
                    "entity1": {"id": e1_id, "name": e1_name, "type": c1.norm_type},
                    "entity2": {"id": e2_id, "name": e2_name, "type": c2.norm_type},
                    "pair_type": pair_type,
                    "gold_relations_for_pair": sorted(gold_set),
                    "gold_relation": gold_relation,
                    "novelty_values_for_gold_relation": sorted(set(novelty_values)),
                    "choice_relations": candidate_relations,
                    "choices": options,
                    "choice_style": choice_style,
                    "answer_index": answer_index,
                    "answer_label": answer_label,
                    "answer_relation": gold_relation,
                    "prompt": prompt,
                }
                items.append(item)
                stats["items_built"] += 1

    return items, dict(stats)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build QA4RE MCQ benchmark items from BioRED BioC JSON.")
    parser.add_argument(
        "--input_json",
        type=Path,
        required=True,
        help="Path to BioRED BioC JSON (e.g., Test.BioC.JSON).",
    )
    parser.add_argument(
        "--output_jsonl",
        type=Path,
        required=True,
        help="Output path for MCQ items JSONL.",
    )
    parser.add_argument(
        "--negatives_per_question",
        type=int,
        default=3,
        help="Number of negative relation options per question.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--skip_multilabel_pairs",
        action="store_true",
        help="Skip concept pairs that have more than one gold relation.",
    )
    parser.add_argument(
        "--infer_allowed_from_train",
        type=Path,
        default=None,
        help=(
            "Optional training JSON path to infer eligible relations by pair type; "
            "if omitted, uses default ALLOWED_RELATIONS table in this script."
        ),
    )
    parser.add_argument(
        "--num_icl_examples",
        type=int,
        default=0,
        help="Optional number of random in-context examples to attach per item.",
    )
    parser.add_argument(
        "--choice_style",
        choices=["verbalized", "label", "label_set"],
        default="verbalized",
        help=(
            "Choice rendering style: 'verbalized' uses sentence templates, "
            "'label' uses raw relation labels with A/B/C/D, "
            "'label_set' removes A/B/C/D and asks for one relation from the candidate set."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with args.input_json.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if args.infer_allowed_from_train:
        allowed_relations = infer_allowed_relations_from_file(args.infer_allowed_from_train)
    else:
        allowed_relations = DEFAULT_ALLOWED_RELATIONS

    items, stats = build_items(
        data=data,
        allowed_relations=allowed_relations,
        negatives_per_question=args.negatives_per_question,
        seed=args.seed,
        skip_multilabel_pairs=args.skip_multilabel_pairs,
        choice_style=args.choice_style,
    )

    if args.num_icl_examples > 0 and items:
        rng = random.Random(args.seed)
        icl_batches = sample_icl_examples(items, args.num_icl_examples, rng)
        for item, icl_examples in zip(items, icl_batches):
            item["in_context_examples"] = icl_examples

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("QA4RE benchmark generation complete.")
    print(json.dumps(stats, indent=2, sort_keys=True))
    if args.infer_allowed_from_train:
        print("allowed_relations_source: inferred_from_train")
    else:
        print("allowed_relations_source: default_static_table")
    print(f"output_jsonl: {args.output_jsonl}")
    print(f"items_written: {len(items)}")


if __name__ == "__main__":
    main()
