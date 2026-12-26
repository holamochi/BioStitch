from typing import Any, Dict


def clean_example(example: Dict[str, Any], full_answer: bool = False) -> Dict[str, Any]:
    binary = example["answer"].split(";")[0].strip().lower()
    if full_answer:
        example["answer"] = example["answer"].strip()
        example["binary_label"] = binary
    else:
        example["answer"] = binary
    return example


def format_example(example: Dict[str, Any], full_answer: bool = False) -> Dict[str, Any]:
    target = example["answer"].strip()
    gt = example["binary_label"] if full_answer else target
    return {
        "prompt": [
            {"role": "user", "content": [{"type": "text", "text": example["question"].strip()}]},
            {"role": "assistant", "content": [{"type": "text", "text": f"Answer: {target}"}]},
        ],
        "dna_sequence": example["variant_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["variant_sequence"],
        "answer": gt,
        "label": gt.lower(),
    }


def format_example_inference(example: Dict[str, Any], full_answer: bool = False) -> Dict[str, Any]:
    gt = example["binary_label"] if full_answer else example["answer"].strip()
    return {
        "prompt": [{"role": "user", "content": [{"type": "text", "text": example["question"].strip()}]}],
        "dna_sequence": example["variant_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["variant_sequence"],
        "answer": gt,
        "label": gt.lower(),
    }
