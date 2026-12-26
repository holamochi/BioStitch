from typing import Any, Dict

_CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")


def _scrub_chat_markers(text: str) -> str:
    for marker in _CHAT_MARKERS:
        if marker in text:
            text = text.replace(marker, " ")
    return text


def clean_example(example: Dict[str, Any]) -> Dict[str, Any]:
    example["answer"] = example["answer"].strip().lower()
    return example


def format_example(example: Dict[str, Any], use_reasoning: bool = True) -> Dict[str, Any]:
    answer = example["answer"].strip()
    reasoning = example.get("reasoning", "").strip() if use_reasoning else ""
    reasoning_scrubbed = _scrub_chat_markers(reasoning) if reasoning else ""
    assistant_msg: Dict[str, Any] = {
        "role": "assistant",
        "content": [{"type": "text", "text": f"Answer: {answer}"}],
        "reasoning_content": reasoning_scrubbed,
    }
    user_msg: Dict[str, Any] = {
        "role": "user",
        "content": [{"type": "text", "text": example["question"].strip()}],
        "reasoning_content": "",
    }
    return {
        "prompt": [user_msg, assistant_msg],
        "dna_sequence": example["variant_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["variant_sequence"],
        "answer": answer,
        "label": answer,
    }


def format_example_inference(example: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt": [
            {
                "role": "user",
                "content": [{"type": "text", "text": example["question"].strip()}],
                "reasoning_content": "",
            }
        ],
        "dna_sequence": example["variant_sequence"],
        "dna_reference_sequence": example["reference_sequence"],
        "dna_mutated_sequence": example["variant_sequence"],
        "answer": example["answer"].strip(),
        "label": example["answer"].strip().lower(),
    }
