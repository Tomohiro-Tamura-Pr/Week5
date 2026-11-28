"""モデルの層の置き換え、サイズ計測、チケットの分類を検証する。"""

from unittest.mock import Mock

import pytest
import torch
from torch import nn

from classify_one import apply_variant, classify, storage_bytes
from quantized_linear import Int4Linear, Int8Linear


@pytest.mark.parametrize(
    "variant, kind",
    [("base", nn.Linear), ("int8", Int8Linear), ("int4", Int4Linear)],
)
def test_replace_only_inner_projection(variant, kind):
    """apply_variant() が model.block[0] を指定どおり扱い、共有している重みを保つか確認する。

    INPUT: variant（str）は base、int8、int4。kind は各ケースで期待するクラス（nn.Linear、
        Int8Linear、Int4Linear）。
    OUTPUT: 戻り値は None。置換数、model.block[0] の型、
        embedding と lm_head が同じ weight を参照することを検証する。
    """
    model = nn.Module()
    model.embedding = nn.Embedding(8, 4)
    model.block = nn.Sequential(nn.Linear(4, 4))
    model.lm_head = nn.Linear(4, 8, bias=False)

    # lm_head と embedding が同じ weight（nn.Parameter）を共有する状態を作る。
    model.lm_head.weight = model.embedding.weight

    # base の戻り値は 0。int8 と int4 では model.block[0] を置き換えるので 1。
    assert apply_variant(model, variant) == int(variant != "base")
    assert isinstance(model.block[0], kind)
    assert model.embedding.weight is model.lm_head.weight


def test_storage_counts_shared_storage_once():
    """storage_bytes() が、weight とその一部を参照する view を二重に数えないか確認する。

    INPUT: 引数なし。8個のfloat32を持つ model.weight と、同じストレージを使う view を用意する。
    OUTPUT: 戻り値は None。storage_bytes(model) が32バイトを返すことを検証する。
    """
    model = nn.Module()
    model.weight = nn.Parameter(torch.ones(8))
    model.register_buffer("view", model.weight.detach()[2:])
    assert storage_bytes(model) == 32


def test_unknown_variant_fails_before_replacement():
    """未対応の variant を指定したときに apply_variant() が失敗するか確認する。

    INPUT: 引数なし。nn.Sequential に nn.Linear を1つ入れ、variant に "unknown" を渡す。
    OUTPUT: 戻り値は None。KeyError が発生し、model[0] が nn.Linear のままであることを検証する。
    """
    model = nn.Sequential(nn.Linear(4, 4))
    with pytest.raises(KeyError):
        apply_variant(model, "unknown")
    assert isinstance(model[0], nn.Linear)


def test_classify_returns_only_generated_answer():
    """classify() が入力を除いた回答のトークンIDだけをデコードするか確認する。

    INPUT: 引数なし。model と tokenizer に Mock を使い、生成結果を [10, 11, 12] に固定する。
    OUTPUT: 戻り値は None。decode() に渡るIDが [12] であること、回答の空白、件名と本文の渡し方を検証する。
    """
    tokenizer = Mock()
    tokenizer.apply_chat_template.return_value = {
        "input_ids": torch.tensor([[10, 11]])
    }
    tokenizer.decode.return_value = " ambiguous "
    model = Mock()

    # generate() の戻り値に、入力IDの 10、11 と、新しく生成した回答IDの 12 を並べる。
    model.generate.return_value = torch.tensor([[10, 11, 12]])
    answer = classify(model, tokenizer, "subject", "description")
    assert answer == " ambiguous "
    assert tokenizer.decode.call_args.args[0].tolist() == [12]
    messages = tokenizer.apply_chat_template.call_args.args[0]
    assert messages[1]["content"] == (
        "Subject: subject\nDescription: description"
    )
