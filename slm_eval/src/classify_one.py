"""CSVの先頭にある英語チケットを1件分類する。実行時に base、int8、int4 のどれを使うか選ぶ。"""

import argparse
import csv
import json
from itertools import chain
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inspect_f16 import MODEL_FILE
from quantized_linear import Int4Linear, Int8Linear


CSV_FILE = Path(__file__).resolve().parents[2] / "data" / "tickets_500.csv"
INSTRUCTION = (
    "Classify the main problem in this support ticket. "
    "Reply with exactly one category.\n"
    "network: signal, coverage, speed, dropped calls, or connectivity\n"
    "device: phones, routers, SIM cards, or eSIM setup\n"
    "billing: charges, refunds, payments, invoices, or fees\n"
    "account: login, passwords, account details, settings, or closure\n"
    "other: anything outside those categories"
)


def apply_variant(model, variant):
    """モデル内の torch.nn.Linear を、variant に応じて量子化する。

    INPUT: model（torch.nn.Module）は読み込んだモデル。
        variant（str）は base、int8、int4 のいずれか。
    OUTPUT: 置き換えた層の数（int）を返す。int8 と int4 は model を直接変更する。base は 0 を返す。
    """

    # base の場合は、読み込んだ F16 モデルで推論する。
    if variant == "base":

        # measure_conversion() に、置き換えた層の数として 0 を返す。
        return 0

    # variant が int8 なら Int8Linear、int4 なら Int4Linear を layer_type に入れる。
    layer_type = {"int8": Int8Linear, "int4": Int4Linear}[variant]

    # lm_head は埋め込み層と重みを共有するため、量子化の対象から外す。

    # targets は置き換える torch.nn.Linear の名前を並べたリスト（list[str]）。
    targets = [
        name
        for name, layer in model.named_modules()
        if isinstance(layer, torch.nn.Linear) and name != "lm_head"
    ]

    # targets から名前を1つずつ取り出し、get_submodule(name) で取得した層を量子化して同じ名前で登録する。
    for name in targets:
        model.set_submodule(name, layer_type(model.get_submodule(name)))

    # measure_conversion() に、置き換えた層の数を返す。
    return len(targets)


def storage_bytes(model):
    """モデルのパラメータとバッファが使っているメモリの合計を求める。

    INPUT: サイズを測る model（torch.nn.Module）。
    OUTPUT: 合計バイト数（int）を返す。複数のテンソルが共有するストレージは1回だけ数える。
    """
    sizes = {}

    # parameters() と buffers() の両方を調べ、量子化した重みと scale も数える。
    for tensor in chain(model.parameters(), model.buffers()):
        storage = tensor.untyped_storage()

        # sizes のキーはデバイスと先頭アドレスの組。同じメモリを共有するテンソルは1件として数える。
        sizes[(tensor.device, storage.data_ptr())] = storage.nbytes()

    # main() に、パラメータとバッファが使うメモリの合計をバイト単位で返す。
    return sum(sizes.values())


def measure_conversion(model, variant):
    """apply_variant() を実行し、その間のプロセスの RSS を測る。

    INPUT: model（torch.nn.Module）と、変換方法を指定する variant（str）。
    OUTPUT: 置き換えた層の数と、測定中に観測した最大 RSS（バイト）をタプルで返す。どちらも int。
    """
    process = psutil.Process()

    # peak に変換開始前の RSS（このプロセスが使っている物理メモリのバイト数）を記録する。
    peak = process.memory_info().rss
    stop = Event()

    def sample():
        """別スレッドで RSS を読み取り、最大値を peak に記録する。

        INPUT: 引数なし。
            process（psutil.Process）から RSS を読み、stop（Event）で終了を判定する。
        OUTPUT: 戻り値は None。測定値がそれまでの最大値を超えたときに peak（int）を更新する。
        """
        nonlocal peak

        # stop がセットされるまで約50ミリ秒ごとに RSS を測り、これまでの最大値を peak に残す。
        while not stop.wait(0.05):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=sample)
    thread.start()
    try:
        replaced = apply_variant(model, variant)
    finally:

        # 変換に失敗しても stop で監視を止め、join() で終了を待つ。
        stop.set()
        thread.join()

    # 終了時の RSS も peak と比較し、main() に置換数と最大 RSS の組を返す。
    return replaced, max(peak, process.memory_info().rss)


@torch.inference_mode()
def classify(model, tokenizer, subject, description):
    """英語のチケット1件をモデルに渡し、生成された回答を取り出す。

    INPUT: model は generate() を呼ぶ言語モデル。tokenizer は model に対応するトークナイザー。
        subject（str）は英語の件名、description（str）は英語の本文。
    OUTPUT: 回答部分のトークンIDをデコードした文字列（str）を返す。空白や大文字・小文字はそのまま残す。
    """

    # system には INSTRUCTION を、user には subject と description を渡す。
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {
            "role": "user",
            "content": f"Subject: {subject}\nDescription: {description}",
        },
    ]

    # messages をトークン化し、モデルが回答を始める位置を示すプロンプトを付ける。
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    # generate() はサンプリングを使わず、入力に続けて最大5トークンを生成する。
    generated = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=5,
        pad_token_id=tokenizer.eos_token_id,
    )

    # generated[0] は入力と回答をつないだトークン列。入力と同じ長さの部分を飛ばし、回答のIDだけを answer に残す。
    answer = generated[0, inputs["input_ids"].shape[1]:]

    # decode() で特殊トークンを取り除き、回答の文字列（str）を main() に返す。
    return tokenizer.decode(answer, skip_special_tokens=True)


def load_variant(variant):
    """ローカルのF16を読み込み、指定されたモデルを推論に使える状態にする。

    INPUT: variant（str）は base、int8、int4 のいずれか。
    OUTPUT: モデル、tokenizer、置換数、変換時の最大RSS、モデルのバイト数。
    """

    # base、int8、int4 はすべて MODEL_FILE の F16 GGUF から読み込む。
    options = {"gguf_file": MODEL_FILE.name, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_FILE.parent, **options)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_FILE.parent, dtype=torch.float16, **options
    )
    replaced, conversion_peak = measure_conversion(model, variant)

    # model.eval() で推論モードに切り替え、storage_bytes() でモデルのサイズをバイト単位で測る。
    model.eval()
    size = storage_bytes(model)

    # 呼び出し元では同じモデルを複数チケットの分類に使える。
    return model, tokenizer, replaced, conversion_peak, size


def main():
    """CSVの先頭のチケットを1件分類し、回答と測定結果を表示する。

    INPUT: 関数の引数はなし。コマンド引数 variant で base、int8、int4 から選ぶ。
        モデルは MODEL_FILE、チケットは CSV_FILE から読み込む。
    OUTPUT: 戻り値は None。チケットID、回答、処理時間、置き換えた層の数、メモリの測定値をJSONで標準出力に書く。
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["base", "int8", "int4"])
    variant = parser.parse_args().variant
    with CSV_FILE.open(encoding="utf-8-sig", newline="") as file:

        # DictReader が返す最初の1行を ticket に入れる。どの variant でも同じ行を使う。
        ticket = next(csv.DictReader(file))

    model, tokenizer, replaced, conversion_peak, size = load_variant(variant)

    # start は classify() を呼ぶ直前の時刻。モデルのロードと量子化は分類時間に含めない。
    start = perf_counter()
    raw = classify(model, tokenizer, ticket["subject"], ticket["description"])

    # base の conversion_peak_rss は null。process_peak_wset はプロセス全体の最大値。
    result = {
        "variant": variant,
        "ticket_id": ticket["ticket_id"],
        "raw_output": raw,
        "seconds": perf_counter() - start,
        "replaced": replaced,
        "model_bytes": size,
        "conversion_peak_rss": conversion_peak if replaced else None,
        "process_peak_wset": psutil.Process().memory_info().peak_wset,
    }
    print(json.dumps(result))


# このファイルを直接実行したときだけ main() で分類を開始する。
if __name__ == "__main__":
    main()
