#!/usr/bin/env python3
"""
Evaluate LLMs on QA4RE MCQ benchmark items.

Default models:
- meta-llama/Llama-3.2-1B-Instruct
- google/gemma-2-2b-it

Input can be JSONL (one item per line) or JSON (array or JSONL-like content).
Each item should contain:
- prompt (preferred), or context/entities/choices fields
- choices (length 4)
- answer_label in {"A","B","C","D"} (or answer_index)
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import random
from pathlib import Path
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODELS = [
    "meta-llama/Llama-3.2-1B-Instruct",
    "google/gemma-2-2b-it",
]

CHOICE_LETTERS = ["A", "B", "C", "D"]
LETTER_PATTERN = re.compile(r"\b([ABCD])\b", re.IGNORECASE)
RELATION_TEMPLATES = {
    "Association": "{E1} is associated with {E2}.",
    "Positive_Correlation": "{E1} is positively correlated with {E2}.",
    "Negative_Correlation": "{E1} is negatively correlated with {E2}.",
    "Bind": "{E1} binds with {E2}.",
    "Comparison": "{E1} is compared with {E2}.",
    "Cotreatment": "{E1} is used as a co-treatment with {E2}.",
    "Drug_Interaction": "{E1} interacts with {E2}.",
    "Conversion": "{E1} is converted to/from {E2}.",
}


def get_choice_style(item: dict) -> str:
    style = str(item.get("choice_style", "verbalized")).strip().lower()
    if style in {"verbalized", "label", "label_set"}:
        return style
    return "verbalized"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LLMs on QA4RE MCQ benchmark.")
    parser.add_argument(
        "--questions_file",
        type=Path,
        required=True,
        help="Path to generated QA4RE questions (.jsonl or .json).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory for model prediction files and summary report.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODELS,
        help="Hugging Face model ids to evaluate.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap on number of questions to evaluate.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=12,
        help="Max generation tokens for the final answer.",
    )
    parser.add_argument(
        "--min_new_tokens",
        type=int,
        default=1,
        help="Minimum generation tokens to avoid immediate empty decoded outputs.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="Batch size for generation.",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="Optional Hugging Face token for gated models (e.g., Llama).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to run inference on.",
    )
    parser.add_argument(
        "--simple_decode_mode",
        action="store_true",
        help=(
            "Decode full returned sequence (prompt + completion) like tokenizer.decode(outputs[0]). "
            "Useful for debugging model text formatting."
        ),
    )
    parser.add_argument(
        "--use_rag",
        action="store_true",
        help="Enable relation-aware retrieval augmentation from BioRED train set.",
    )
    parser.add_argument(
        "--rag_train_file",
        type=Path,
        default=None,
        help="BioRED train BioC JSON used to build retrieval examples when --use_rag is on.",
    )
    parser.add_argument(
        "--rag_context_chars",
        type=int,
        default=320,
        help="Max chars from retrieved train context to include per relation.",
    )
    parser.add_argument(
        "--rag_top_k",
        type=int,
        default=1,
        help="Number of retrieved examples per choice relation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for deterministic retrieval tie-breaking.",
    )
    return parser.parse_args()


def load_questions(path: Path) -> List[dict]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    # Try strict JSON first.
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            return [parsed]
    except json.JSONDecodeError:
        pass

    # Fallback to JSONL.
    items = []
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


def normalize_answer_label(item: dict) -> str:
    if "answer_label" in item and str(item["answer_label"]).strip():
        label = str(item["answer_label"]).strip().upper()
        if label in CHOICE_LETTERS:
            return label
    if "answer_index" in item:
        idx = int(item["answer_index"])
        if 0 <= idx < 4:
            return CHOICE_LETTERS[idx]
    raise ValueError("Item missing valid answer_label/answer_index.")


def normalize_gold_answer(item: dict) -> Tuple[str, str]:
    """
    Returns (answer_mode, gold_answer).
    - answer_mode == "abcd": gold answer is A/B/C/D
    - answer_mode == "relation": gold answer is one relation label
    """
    style = get_choice_style(item)
    if style == "label_set":
        relation = item.get("answer_relation") or item.get("gold_relation")
        if relation and str(relation).strip():
            return "relation", str(relation).strip()
        choices = item.get("choices", [])
        if isinstance(choices, list) and choices:
            # Fallback via answer index if explicit label is absent.
            if "answer_index" in item:
                idx = int(item["answer_index"])
                if 0 <= idx < len(choices):
                    return "relation", str(choices[idx]).strip()
        raise ValueError("label_set item missing answer_relation/gold_relation/valid answer_index.")
    return "abcd", normalize_answer_label(item)


def build_fallback_prompt(item: dict) -> str:
    context = item.get("context", "")
    entity1 = item.get("entity1", {})
    entity2 = item.get("entity2", {})
    e1_name = entity1["name"] if isinstance(entity1, dict) and "name" in entity1 else "E1"
    e2_name = entity2["name"] if isinstance(entity2, dict) and "name" in entity2 else "E2"
    choices = item.get("choices", [])

    lines = [
        f"Context: {context}",
        f'Entities: E1 = "{e1_name}", E2 = "{e2_name}"',
        "Question: Which option best describes the relation between E1 and E2 in the abstract?",
    ]
    lines.extend([f"{CHOICE_LETTERS[i]}) {choices[i]}" for i in range(min(4, len(choices)))])
    lines.append("Answer: (A/B/C/D only)")
    return "\n".join(lines)


def build_user_prompt(item: dict) -> str:
    prompt = item.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        base_prompt = prompt.strip()
    else:
        base_prompt = build_fallback_prompt(item)

    style = get_choice_style(item)
    if style == "label_set":
        instruction = (
            "Read the question and output only one relation label from the provided candidate set.\n"
            "Do not output explanations."
        )
    else:
        instruction = (
            "Read the multiple-choice question and output only one letter: A, B, C, or D.\n"
            "Do not output explanations."
        )
    return f"{instruction}\n\n{base_prompt}"


def batchify(seq: Sequence[dict], batch_size: int) -> List[List[dict]]:
    return [list(seq[i : i + batch_size]) for i in range(0, len(seq), batch_size)]


def sanitize_name(value: str) -> str:
    return value.replace("/", "__").replace(".", "_").replace(" ", "_")


def write_json(path: Path, data: dict) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def expand_concept_ids(identifier: str) -> List[str]:
    raw = (identifier or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    ordered_unique = []
    for cid in [raw] + parts:
        if cid not in ordered_unique:
            ordered_unique.append(cid)
    return ordered_unique


def collect_doc_context(doc: dict) -> str:
    passages = sorted(doc.get("passages", []), key=lambda x: x.get("offset", 0))
    texts = [p.get("text", "").strip() for p in passages if p.get("text")]
    return " ".join([t for t in texts if t]).strip()


def collect_concept_display_names(doc: dict) -> Dict[str, str]:
    mentions: Dict[str, Counter] = defaultdict(Counter)
    for passage in doc.get("passages", []):
        for ann in passage.get("annotations", []):
            infons = ann.get("infons", {})
            identifier = infons.get("identifier")
            mention = ann.get("text")
            if not identifier or not mention:
                continue
            for cid in expand_concept_ids(identifier):
                mentions[cid][mention] += 1
    display_names: Dict[str, str] = {}
    for cid, cnt in mentions.items():
        max_freq = max(cnt.values())
        candidates = [m for m, c in cnt.items() if c == max_freq]
        display_names[cid] = sorted(candidates, key=lambda x: (len(x), x))[0]
    return display_names


def tokenize_for_overlap(text: str) -> Set[str]:
    return set(re.findall(r"[A-Za-z0-9_]+", (text or "").lower()))


def trim_text(text: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def relation_statement(relation: str, e1_name: str, e2_name: str) -> str:
    template = RELATION_TEMPLATES.get(relation)
    if template is not None:
        return template.format(E1=e1_name, E2=e2_name)
    return f"{e1_name} has the {relation} relation with {e2_name}."


def build_relation_rag_index(train_file: Path) -> Dict[str, List[dict]]:
    with train_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    relation_to_examples: Dict[str, List[dict]] = defaultdict(list)
    for doc in data.get("documents", []):
        doc_id = doc.get("id")
        context = collect_doc_context(doc)
        if not context:
            continue
        concept_name = collect_concept_display_names(doc)
        for rel in doc.get("relations", []):
            infons = rel.get("infons", {})
            r = infons.get("type")
            e1 = infons.get("entity1")
            e2 = infons.get("entity2")
            if not r or not e1 or not e2:
                continue
            e1_name = concept_name.get(e1, e1)
            e2_name = concept_name.get(e2, e2)
            relation_to_examples[r].append(
                {
                    "doc_id": doc_id,
                    "relation": r,
                    "e1_name": e1_name,
                    "e2_name": e2_name,
                    "context": context,
                    "context_tokens": tokenize_for_overlap(context),
                }
            )
    return relation_to_examples


def select_rag_examples_for_relation(
    relation_examples: Dict[str, List[dict]],
    relation: str,
    query_context: str,
    top_k: int,
    rng: random.Random,
) -> List[dict]:
    candidates = relation_examples.get(relation, [])
    if not candidates:
        return []
    q_tokens = tokenize_for_overlap(query_context)
    scored = []
    for ex in candidates:
        overlap = len(q_tokens & ex["context_tokens"]) if q_tokens else 0
        scored.append((overlap, rng.random(), ex))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [x[2] for x in scored[: max(1, top_k)]]


def build_user_prompt_with_rag(
    item: dict,
    relation_examples: Dict[str, List[dict]],
    rag_context_chars: int,
    rag_top_k: int,
    rng: random.Random,
) -> str:
    base_prompt = build_user_prompt(item)
    choice_relations = item.get("choice_relations", [])
    if not isinstance(choice_relations, list) or not choice_relations:
        return base_prompt

    query_context = item.get("context", "")
    rag_lines = [
        "Retrieved training examples (for relation labels):",
    ]
    for relation in choice_relations[:4]:
        relation = str(relation)
        picked = select_rag_examples_for_relation(
            relation_examples=relation_examples,
            relation=relation,
            query_context=query_context,
            top_k=rag_top_k,
            rng=rng,
        )
        if not picked:
            rag_lines.append(f"- {relation}: no retrieval found.")
            continue
        for ex in picked:
            relation_text = relation_statement(
                relation=relation,
                e1_name=ex["e1_name"],
                e2_name=ex["e2_name"],
            )
            rag_lines.append(
                f"- {relation} | doc {ex['doc_id']}: {relation_text}"
            )
            rag_lines.append(f"  Text: {trim_text(ex['context'], rag_context_chars)}")
    rag_block = "\n".join(rag_lines)
    return f"{base_prompt}\n\n{rag_block}"


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("--device cuda requested but CUDA is not available.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_choice_letter(
    text: str,
    choices: Sequence[str],
) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None

    # 1) Direct A/B/C/D detection.
    m = LETTER_PATTERN.search(text)
    if m:
        return m.group(1).upper()

    # 2) Try matching choice text (useful if model answers with full relation label).
    #print(text)
    low = text.lower()
    for i, choice in enumerate(choices[:4]):
        if str(choice).strip().lower() in low:
            return CHOICE_LETTERS[i]

    # 3) Try single-token relation label in vanilla mode.
    first_word = low.split()[0] if low.split() else ""
    for i, choice in enumerate(choices[:4]):
        if first_word == str(choice).strip().lower():
            return CHOICE_LETTERS[i]

    return None


def extract_relation_label(
    text: str,
    choices: Sequence[str],
) -> Optional[str]:
    text = (text or "").strip()
    if not text:
        return None
    rel_choices = [str(c).strip() for c in choices if str(c).strip()]
    if not rel_choices:
        return None

    # 1) Exact match.
    for rel in rel_choices:
        if text.lower() == rel.lower():
            return rel

    # 2) First token / first line match.
    first_line = text.splitlines()[0].strip()
    first_token = re.split(r"[\s,;:.()\[\]{}]+", first_line)[0] if first_line else ""
    for rel in rel_choices:
        if first_line.lower() == rel.lower() or first_token.lower() == rel.lower():
            return rel

    # 3) Relation label appears in text.
    low = text.lower()
    for rel in rel_choices:
        rel_low = rel.lower()
        if rel_low in low:
            return rel
    return None


def build_chat_inputs(tokenizer: AutoTokenizer, prompts: Sequence[str]) -> List[str]:
    rendered = []
    has_template = getattr(tokenizer, "chat_template", None) is not None
    for prompt in prompts:
        if has_template:
            messages_with_system = [
                {"role": "system", "content": "You are a careful biomedical relation extraction assistant."},
                {"role": "user", "content": prompt},
            ]
            messages_user_only = [{"role": "user", "content": prompt}]
            try:
                text = tokenizer.apply_chat_template(
                    messages_with_system,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception as exc:
                if "System role not supported" in str(exc):
                    text = tokenizer.apply_chat_template(
                        messages_user_only,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                else:
                    raise
        else:
            text = prompt
        rendered.append(text)
    return rendered


def evaluate_model(
    model_name: str,
    questions: Sequence[dict],
    output_dir: Path,
    questions_file: Path,
    max_new_tokens: int,
    min_new_tokens: int,
    batch_size: int,
    device: torch.device,
    simple_decode_mode: bool,
    use_rag: bool,
    relation_examples: Optional[Dict[str, List[dict]]],
    rag_context_chars: int,
    rag_top_k: int,
    seed: int,
    hf_token: Optional[str] = None,
) -> Dict[str, float]:
    print(f"\n=== Evaluating model: {model_name} ===")
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=hf_token,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    model_safe_name = sanitize_name(model_name)
    dataset_tag = sanitize_name(questions_file.stem)
    pred_path = output_dir / f"{dataset_tag}__{model_safe_name}.predictions.jsonl"

    correct = 0
    attempted = 0
    unparsable = 0
    rag_rng = random.Random(seed)

    batches = batchify(questions, batch_size=batch_size)
    with pred_path.open("w", encoding="utf-8") as out_f:
        progress = tqdm(
            batches,
            desc=f"{model_name} answering",
            unit="batch",
            leave=True,
        )
        for batch in progress:
            if use_rag and relation_examples is not None:
                prompts = [
                    build_user_prompt_with_rag(
                        item=item,
                        relation_examples=relation_examples,
                        rag_context_chars=rag_context_chars,
                        rag_top_k=rag_top_k,
                        rng=rag_rng,
                    )
                    for item in batch
                ]
            else:
                prompts = [build_user_prompt(item) for item in batch]
            input_texts = build_chat_inputs(tokenizer, prompts)
            inputs = tokenizer(
                input_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=min(tokenizer.model_max_length, 8192),
            ).to(device)

            with torch.no_grad():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=min_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            sequences = generated
            input_lens = inputs["attention_mask"].sum(dim=1).tolist()
            outputs_clean: List[str] = []
            outputs_raw: List[str] = []
            generated_clean: List[str] = []
            generated_raw: List[str] = []
            outputs_token_ids: List[List[int]] = []
            for i, seq in enumerate(sequences):
                prompt_len_i = int(input_lens[i])
                gen_tokens = seq[prompt_len_i:]
                token_ids = gen_tokens.tolist()
                text_raw_gen = tokenizer.decode(gen_tokens, skip_special_tokens=False)
                text_clean_gen = tokenizer.decode(gen_tokens, skip_special_tokens=True)
                if simple_decode_mode:
                    text_raw = tokenizer.decode(seq, skip_special_tokens=False)
                    text_clean = tokenizer.decode(seq, skip_special_tokens=True)
                else:
                    text_raw = text_raw_gen
                    text_clean = text_clean_gen
                outputs_token_ids.append(token_ids)
                outputs_raw.append(text_raw)
                outputs_clean.append(text_clean)
                generated_raw.append(text_raw_gen)
                generated_clean.append(text_clean_gen)

            for i, (
                item,
                model_out_clean,
                model_out_raw,
                model_out_generated_clean,
                model_out_generated_raw,
                model_out_token_ids,
            ) in enumerate(
                zip(batch, outputs_clean, outputs_raw, generated_clean, generated_raw, outputs_token_ids)
            ):
                answer_mode, gold = normalize_gold_answer(item)
                # Parse answer from generated continuation only to avoid matching labels in the prompt.
                if answer_mode == "relation":
                    pred = extract_relation_label(model_out_generated_clean, item.get("choices", []))
                else:
                    pred = extract_choice_letter(model_out_generated_clean, item.get("choices", []))
                if pred is None:
                    unparsable += 1
                    pred = "none"
                attempted += 1
                is_correct = pred == gold
                if is_correct:
                    correct += 1

                record = {
                    "doc_id": item.get("doc_id"),
                    "gold_answer": gold,
                    "answer_mode": answer_mode,
                    "pred_answer": pred,
                    "is_correct": is_correct,
                    "raw_model_output": model_out_raw,
                    "clean_model_output": model_out_clean,
                    "raw_generated_output": model_out_generated_raw,
                    "clean_generated_output": model_out_generated_clean,
                    "simple_decode_mode": simple_decode_mode,
                    "generated_token_ids": model_out_token_ids,
                    "prompt": item.get("prompt"),
                    "full_prompt_used": prompts[i],
                    "use_rag": use_rag,
                    "choices": item.get("choices"),
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            progress.set_postfix(
                answered=attempted,
                total=len(questions),
                acc=f"{(correct / attempted) if attempted else 0.0:.3f}",
            )

    accuracy = correct / attempted if attempted else 0.0
    parsed_rate = (attempted - unparsable) / attempted if attempted else 0.0
    metrics = {
        "dataset_file": str(questions_file),
        "dataset_name": questions_file.name,
        "model": model_name,
        "model_tag": model_safe_name,
        "run_name": f"{dataset_tag}__{model_safe_name}",
        "num_questions": attempted,
        "num_correct": correct,
        "accuracy": accuracy,
        "num_unparsable": unparsable,
        "parsed_rate": parsed_rate,
        "use_rag": use_rag,
        "predictions_file": str(pred_path),
    }

    # Free memory before next model.
    del model
    del tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {args.output_dir}")
    device = resolve_device(args.device)
    print(f"Using device: {device}")
    relation_examples = None
    if args.use_rag:
        if args.rag_train_file is None:
            raise ValueError("--use_rag requires --rag_train_file <Train.BioC.JSON>")
        print(f"Building RAG index from: {args.rag_train_file}")
        relation_examples = build_relation_rag_index(args.rag_train_file)
        print(f"RAG index ready with {len(relation_examples)} relations.")
    questions = load_questions(args.questions_file)
    if args.max_samples is not None:
        questions = questions[: args.max_samples]
    if not questions:
        raise ValueError(f"No questions found in {args.questions_file}")

    # Validate required fields early.
    for item in questions:
        _ = normalize_gold_answer(item)
        if not isinstance(item.get("choices", []), list) or len(item.get("choices", [])) < 4:
            raise ValueError("Each item must contain at least 4 choices.")

    summary = {
        "questions_file": str(args.questions_file),
        "questions_file_name": args.questions_file.name,
        "questions_file_stem": args.questions_file.stem,
        "num_questions": len(questions),
        "models": [],
    }

    for model_name in args.models:
        metrics = evaluate_model(
            model_name=model_name,
            questions=questions,
            output_dir=args.output_dir,
            questions_file=args.questions_file,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            batch_size=args.batch_size,
            device=device,
            simple_decode_mode=args.simple_decode_mode,
            use_rag=args.use_rag,
            relation_examples=relation_examples,
            rag_context_chars=args.rag_context_chars,
            rag_top_k=args.rag_top_k,
            seed=args.seed,
            hf_token=args.hf_token,
        )
        summary["models"].append(metrics)
        # Save a separate summary per model.
        model_tag = sanitize_name(model_name)
        dataset_tag = sanitize_name(args.questions_file.stem)
        per_model_summary_filename = f"summary__{dataset_tag}__{model_tag}.json"
        per_model_summary_path = args.output_dir / per_model_summary_filename
        per_model_summary = {
            "questions_file": str(args.questions_file),
            "questions_file_name": args.questions_file.name,
            "questions_file_stem": args.questions_file.stem,
            "num_questions": len(questions),
            "model": metrics,
        }
        write_json(per_model_summary_path, per_model_summary)

    dataset_tag = sanitize_name(args.questions_file.stem)
    model_tags = [sanitize_name(m) for m in args.models]
    model_part = "__".join(model_tags)
    # Keep filename manageable on shared filesystems.
    if len(model_part) > 120:
        model_part = f"{len(model_tags)}models"
    summary_filename = f"summary__{dataset_tag}__{model_part}.json"
    summary_path = args.output_dir / summary_filename
    write_json(summary_path, summary)

    print(f"\nSaved summary: {summary_path}")


if __name__ == "__main__":
    main()
