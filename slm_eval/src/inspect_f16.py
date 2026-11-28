"""配布されたLlamaのF16をCPUで開き、最初のLinear層を確認する。"""

from pathlib import Path
from time import perf_counter

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_FILE = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "llama"
    / "02_Llama-3.2-3B-Instruct-f16.gguf"
)


def first_linear(model):
    """モデルの中で最初に見つかるLinear層を取得する。

    INPUT: model は調べるPyTorchモデル。
    OUTPUT: 最初に見つかった torch.nn.Linear の名前（name）と、
        torch.nn.Linear のインスタンス（layer）を (name, layer) のタプルで返す。
        torch.nn.Linear が見つからない場合は ValueError。
    """

    # model.named_modules() から、モデル内の名前（name）とモジュール（layer）を順に取り出す。
    for name, layer in model.named_modules():

        # layer が torch.nn.Linear のインスタンスかを確認する。
        if isinstance(layer, torch.nn.Linear):

            # name はモデル内での名前（str）、layer は torch.nn.Linear のインスタンス。
            return name, layer

    # torch.nn.Linear が1つもなかった場合は ValueError を呼び出し元に伝える。
    raise ValueError("Model contains no Linear layer")


def main():
    """LlamaのF16をロードし、トークナイザーと最初の torch.nn.Linear を確認する。

    INPUT: 引数なし。MODEL_FILE（Path）が指すローカルのGGUFを読み込む。
    OUTPUT: 戻り値は None。Hello のトークンID、layer.weight の shape・dtype・device、
        ロード時間、プロセスのピークメモリを標準出力に書く。
    """

    # MODEL_FILE がファイルを指していなければ、ロード前に FileNotFoundError を出す。
    if not MODEL_FILE.is_file():
        raise FileNotFoundError(MODEL_FILE)
    available_gib = psutil.virtual_memory().available / 2**30
    print(f"Available RAM: {available_gib:.2f} GiB", flush=True)
    options = {"gguf_file": MODEL_FILE.name, "local_files_only": True}

    # GGUF から tokenizer を読み込み、encode("Hello") が返すトークンIDを確認する。
    tokenizer = AutoTokenizer.from_pretrained(MODEL_FILE.parent, **options)
    print(
        "Tokenizer:", type(tokenizer).__name__, tokenizer.encode("Hello"),
        flush=True,
    )
    start = perf_counter()

    # F16モデルを開き、最初のLinear層の weight の shape・dtype・device を調べる。
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_FILE.parent, dtype=torch.float16, **options
    )
    name, layer = first_linear(model)
    print(
        f"{name}: shape={tuple(layer.weight.shape)}, "
        f"dtype={layer.weight.dtype}, device={layer.weight.device}"
    )
    print(f"Model load: {perf_counter() - start:.2f} s")
    peak_gib = psutil.Process().memory_info().peak_wset / 2**30
    print(f"Peak process working set: {peak_gib:.2f} GiB")


# このファイルを直接実行したときだけ main() で GGUF を読み込む。
if __name__ == "__main__":
    main()
