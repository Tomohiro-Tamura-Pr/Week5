"""Run the three Qwen FP16-derived variants with the paired baseline prompt."""
import hashlib
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import gguf
from filelock import FileLock

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "src"
sys.path.insert(0, str(SRC))
import classify_one as c
import evaluate as e

FIRST, SECOND = sorted((c.MODEL_FILE.parent.parent / "qwen").glob("*fp16*"))
SUFFIX = ("\n\nWhich category best describes the customer's main problem? "
          "Choose network, device, billing, account, or other. Use other only "
          "if none of the first four fits. Answer with the category name alone.")
DB = OUT / "results.sqlite3"


def load(variant):
    """Read both GGUF shards and convert linear weights for the selected variant."""
    reader = gguf.GGUFReader

    def joined(path, *args, **kwargs):
        assert Path(path).resolve() == FIRST
        result = reader(path, *args, **kwargs)
        result.tensors.extend(reader(str(SECOND)).tensors)
        names = {tensor.name for tensor in result.tensors}
        assert len(names) == len(result.tensors) == int(
            result.fields["split.tensors.count"].contents()
        )
        return result

    opts = dict(gguf_file=FIRST.name, local_files_only=True)
    with patch.object(gguf, "GGUFReader", joined):
        tokenizer = c.AutoTokenizer.from_pretrained(FIRST.parent, **opts)
        model, info = c.AutoModelForCausalLM.from_pretrained(
            FIRST.parent, dtype=c.torch.float16, output_loading_info=True, **opts
        )
    assert not info["missing_keys"] and not info["mismatched_keys"]
    replaced, peak = c.measure_conversion(model, variant)
    assert variant == "base" or replaced > 0
    model.eval()
    return model, tokenizer, replaced, peak, c.storage_bytes(model)


def predict(model, tokenizer, subject, description):
    """Append the fixed comparison instruction before template rendering."""
    render = tokenizer.apply_chat_template

    def with_suffix(messages, **kwargs):
        messages[-1]["content"] += SUFFIX
        return render(messages, **kwargs)

    with patch.object(tokenizer, "apply_chat_template", with_suffix):
        return c.classify(model, tokenizer, subject, description)


def main():
    tickets = e.read_tickets(c.CSV_FILE, 500)
    if len(sys.argv) == 2:
        e.evaluate_variant(DB, sys.argv[1], tickets, load, predict)
        return
    with FileLock(OUT / "evaluation.lock", timeout=0):
        e.MODEL_FILE = FIRST
        digest = hashlib.sha256(e.run_signature(tickets).encode())
        digest.update(Path(__file__).read_bytes())
        digest.update(str((SECOND.name, SECOND.stat().st_size,
                           SECOND.stat().st_mtime_ns)).encode())
        with closing(sqlite3.connect(DB)) as db:
            e.prepare(db, digest.hexdigest())
        for variant in e.VARIANTS:
            subprocess.run([sys.executable, "-B", __file__, variant], check=True)
        with closing(sqlite3.connect(DB)) as db:
            e.export(db, tickets, OUT / "results.xlsx")


if __name__ == "__main__":
    main()
