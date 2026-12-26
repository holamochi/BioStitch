from typing import Any, Dict


def clean_example(example: Dict[str, Any]) -> Dict[str, Any]:
    example["answer"] = (
        example["answer"].replace("[", "").replace("]", "").replace("'", "").replace("_", " ").strip()
    )
    return example


def format_example(example: Dict[str, Any]) -> Dict[str, Any]:
    answer = example["answer"].strip()
    label = example["cleaned_pathogenicity"].strip().lower()
    assistant_text = f"Answer: {answer}"
    return {
        "prompt": [
            {"role": "user", "content": [{"type": "text", "text": example["question"].strip()}]},
            {
                "role": "assistant",
                "reasoning_content": assistant_text,
                "content": [{"type": "text", "text": assistant_text}],
            },
        ],
        "dna_sequence": example["mutated_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["mutated_sequence"],
        "answer": answer,
        "label": label,
    }


def format_example_inference(example: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt": [{"role": "user", "content": [{"type": "text", "text": example["question"].strip()}]}],
        "dna_sequence": example["mutated_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["mutated_sequence"],
        "answer": example["cleaned_pathogenicity"].strip().lower(),
        "label": example["cleaned_pathogenicity"].strip().lower(),
    }
