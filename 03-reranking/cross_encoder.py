"""A small cross-encoder that scores how well a passage answers a question.

An embedding model turns question and passage into vectors separately. A
cross-encoder reads both together, so it can compare them word by word. That is
more accurate but too slow for every chunk, so it only sees the candidates that
the first search found.

Runs locally with onnxruntime (installed with chromadb). The model is about
92 MB and is downloaded once to the Hugging Face cache.
"""
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Padding, Tokenizer, Truncation

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"  # pinned so results are repeatable
MAX_TOKENS = 512  # the model's limit for question + passage


class CrossEncoder:
    def __init__(self):
        tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
        tokenizer.truncation = Truncation(MAX_TOKENS, strategy="only_second")  # never cut the question
        tokenizer.padding = Padding()  # pad each batch to its longest passage
        self.tokenizer = tokenizer.compile()
        self.session = ort.InferenceSession(
            hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION),
            providers=["CPUExecutionProvider"],
        )

    def scores(self, question: str, passages: list[str]) -> list[float]:
        """One relevance score per passage. Higher is better; the scale has no fixed range."""
        if not passages:
            return []
        encoded = self.tokenizer.encode_batch([(question, p) for p in passages])
        inputs = {
            "input_ids": [e.ids for e in encoded],
            "attention_mask": [e.attention_mask for e in encoded],
            "token_type_ids": [e.type_ids for e in encoded],  # 0 = question, 1 = passage
        }
        inputs = {name: np.array(rows, dtype=np.int64) for name, rows in inputs.items()}
        return self.session.run(None, inputs)[0].reshape(-1).tolist()
