from typing import Any, Dict, List, Optional, Union

from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput


class DLProcessor(ProcessorMixin):
    attributes = ["tokenizer", "dna_tokenizer"]
    valid_kwargs = ["chat_template"]
    tokenizer_class = ("PreTrainedTokenizer", "PreTrainedTokenizerFast")

    dna_tokenizer_class = ("PreTrainedTokenizer", "PreTrainedTokenizerFast")

    def __init__(self, tokenizer=None, dna_tokenizer=None, chat_template=None, **kwargs):
        self.tokenizer = tokenizer
        self.dna_tokenizer = dna_tokenizer

        if not hasattr(self.tokenizer, "pad_token") or self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        chat_template = chat_template or getattr(self.tokenizer, "chat_template", None)
        super().__init__(tokenizer, dna_tokenizer, chat_template=chat_template)

    def tokenize_dna_sequences(
        self,
        dna_sequences: List[str],
        max_length: int = 2048,
        return_tensors: str = "pt",
    ):

        if not dna_sequences:
            return None

        return self.dna_tokenizer(
            dna_sequences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors=return_tensors,
            return_attention_mask=True,
            add_special_tokens=False,
        )

    def __call__(
        self,
        text: Optional[
            Union[TextInput, PreTokenizedInput, List[TextInput], List[PreTokenizedInput]]
        ] = None,
        dna_sequences: Optional[List[str]] = None,
        max_length_text: int = 512,
        max_length_dna: int = 2048,
        return_tensors: str = "pt",
        padding: bool = True,
        padding_side: str = "left",
        add_special_tokens: bool = False,
        **kwargs,
    ) -> BatchFeature:

        if not isinstance(text, list):
            text = [text]

        dna_inputs: Dict[str, Any] = {}
        if dna_sequences is not None:
            dna_tok = self.tokenize_dna_sequences(
                dna_sequences,
                max_length=max_length_dna,
                return_tensors=return_tensors,
            )
            if dna_tok is not None:
                dna_inputs = {"dna_tokenized": dna_tok}

        dna_ref_sequences = kwargs.pop("dna_ref_sequences", None)
        dna_alt_sequences = kwargs.pop("dna_alt_sequences", None)
        if dna_ref_sequences is not None or dna_alt_sequences is not None:
            if dna_ref_sequences is None or dna_alt_sequences is None:
                raise ValueError("dna_ref_sequences and dna_alt_sequences must be provided together.")
            dna_ref_tok = self.tokenize_dna_sequences(
                dna_ref_sequences,
                max_length=max_length_dna,
                return_tensors=return_tensors,
            )
            dna_alt_tok = self.tokenize_dna_sequences(
                dna_alt_sequences,
                max_length=max_length_dna,
                return_tensors=return_tensors,
            )
            if dna_ref_tok is not None and dna_alt_tok is not None:
                dna_inputs.update(
                    {
                        "dna_ref_tokenized": dna_ref_tok,
                        "dna_alt_tokenized": dna_alt_tok,
                    }
                )

        orig_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = padding_side

        text_inputs = self.tokenizer(
            text,
            max_length=max_length_text,
            return_tensors=return_tensors,
            padding=padding,
            truncation=True,
            add_special_tokens=add_special_tokens,
        )

        self.tokenizer.padding_side = orig_padding_side

        return BatchFeature(data={**text_inputs, **dna_inputs})

    def batch_decode(self, *args, **kwargs) -> List[str]:
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs) -> str:
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self) -> List[str]:
        return list(
            dict.fromkeys(
                self.tokenizer.model_input_names
                + ["dna_tokenized"]
                + ["dna_ref_tokenized", "dna_alt_tokenized"]
            )
        )
