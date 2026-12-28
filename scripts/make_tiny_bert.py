"""Build a tiny random BERT from the sample vocabulary, so CI can run notebook 03 offline-fast.

Its scores mean nothing; the point is that the training code path executes.

    python scripts/make_tiny_bert.py /tmp/tiny-bert
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from src.evaluation import load_data  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
words = sorted({w for text in load_data("data/sample_anon.csv")["clean_text"] for w in text.split()})
vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]
(out / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
tokenizer = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)})
tokenizer.save_pretrained(out)
config = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64)
BertModel(config).save_pretrained(out)  # no classifier head, like the real IndoBERT
check = BertTokenizerFast.from_pretrained(out)("angsuran tidak sesuai")["input_ids"]
assert 1 not in check, "tokenizer did not load the vocabulary"
print(f"Tiny model with {len(vocab)} tokens written to {out}")
