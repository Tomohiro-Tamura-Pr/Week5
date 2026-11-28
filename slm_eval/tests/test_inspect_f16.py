"""最初のLinear層を探す処理を検証する。"""

import pytest
from torch import nn

from inspect_f16 import first_linear


def test_first_linear_finds_nested_layer():
    """first_linear() が入れ子の nn.Sequential 内にある nn.Linear を見つけられるか確認する。

    INPUT: 引数なし。model の2番目の要素に nn.Sequential(layer) を置く。
        layer は nn.Linear(3, 2)。
    OUTPUT: 戻り値は None。
        first_linear(model) が名前 "1.0" と layer のタプルを返すことを検証する。
    """
    layer = nn.Linear(3, 2)
    model = nn.Sequential(nn.ReLU(), nn.Sequential(layer))

    # "1.0" は外側の Sequential の1番目、内側の0番目にある layer の名前（添字は0始まり）。
    assert first_linear(model) == ("1.0", layer)


def test_first_linear_reports_missing_layer():
    """first_linear() に nn.Linear を含まないモデルを渡した場合を確認する。

    INPUT: 引数なし。モデルとして nn.ReLU() を渡す。
    OUTPUT: 戻り値は None。ValueError が発生し、
        メッセージに "no Linear layer" が含まれることを検証する。
    """
    with pytest.raises(ValueError, match="no Linear layer"):
        first_linear(nn.ReLU())
