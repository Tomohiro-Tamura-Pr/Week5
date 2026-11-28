"""量子化した重みの値と、復元した層の出力を検証する。"""

import pytest
import torch
from torch import nn

from quantized_linear import Int4Linear, Int8Linear


@pytest.mark.parametrize("kind", [Int8Linear, Int4Linear])
@pytest.mark.parametrize("bias", [True, False])
def test_forward_matches_exactly_representable_weights(kind, bias):
    """正確に表現できる重みで、量子化の前後の重みと出力を比較する。

    INPUT: kind は Int8Linear または Int4Linear。
        bias（bool）は元の nn.Linear にバイアスを持たせるかを指定する。
    OUTPUT: 戻り値は None。restore_weight() と元の重み、
        converted(inputs) と layer(inputs) をそれぞれ比較する。
    """
    layer = nn.Linear(3, 2, bias=bias).half()

    # layer.weight にテスト用の値を直接書き込む間は、torch.no_grad() で勾配の記録を止める。
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-2, 0, 2], [0, 0, 0]]))
    converted = kind(layer)
    torch.testing.assert_close(
        converted.restore_weight(), layer.weight.float()
    )
    inputs = torch.tensor([[[1, 2, 3]]], dtype=torch.float16)
    torch.testing.assert_close(converted(inputs), layer(inputs))


def test_int8_uses_independent_row_scales_and_rounds():
    """Int8Linear が重みの行ごとにスケールを計算し、値を整数に丸めるか確認する。

    INPUT: 引数なし。絶対値の最大が127の行と254の行を layer.weight に設定する。
    OUTPUT: 戻り値は None。converted.scale の値、
        converted.weight_int8 の値と dtype を検証する。
    """
    layer = nn.Linear(2, 2, bias=False)
    layer.weight = nn.Parameter(torch.tensor([[127., -3.4], [254., 5.]]))
    converted = Int8Linear(layer)
    assert converted.scale.tolist() == [[1], [2]]
    assert converted.weight_int8.tolist() == [[127, -3], [127, 2]]
    assert converted.weight_int8.dtype == torch.int8


def test_int4_group_scales_packing_and_partial_last_group():
    """Int4Linear が端数のあるグループを含む7個の重みを格納・復元できるか確認する。

    INPUT: 引数なし。7列の layer.weight と group_size=3 を使う。
    OUTPUT: 戻り値は None。scale の値、packed_weight のバイト列と dtype、
        restore_weight() が返す7個の値を検証する。
    """
    layer = nn.Linear(7, 1, bias=False)
    layer.weight = nn.Parameter(
        torch.tensor([[-7.0, 2.4, 7.0, 0.0, 0.0, 0.0, -70.0]])
    )
    converted = Int4Linear(layer, group_size=3)
    assert converted.scale.flatten().tolist() == [1, 1, 10]
    assert converted.packed_weight.dtype == torch.uint8

    # 先頭の値 −7 と 2 は1バイトの 0x29 になる。最後の −7 はゼロと組み合わせるので 0x09 になる。
    assert converted.packed_weight.tolist() == [[0x29, 0x07, 0, 0x09]]
    assert converted.restore_weight().tolist() == [[-7, 2, 7, 0, 0, 0, -70]]


def test_invalid_group_size():
    """Int4Linear が group_size=0 を受け付けないことを確認する。

    INPUT: 引数なし。nn.Linear(3, 2) と group_size=0 を Int4Linear に渡す。
    OUTPUT: 戻り値は None。ValueError が発生し、メッセージに "positive" が含まれることを検証する。
    """
    with pytest.raises(ValueError, match="positive"):
        Int4Linear(nn.Linear(3, 2), group_size=0)
