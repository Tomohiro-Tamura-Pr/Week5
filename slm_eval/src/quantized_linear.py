"""重みを量子化して保存し、forward() で浮動小数点に戻すLinear層。"""

import torch
from torch import nn
from torch.nn import functional as F


def symmetric_quantize(weights, limit):
    """重みをグループごとに量子化し、整数値とスケールを求める。

    INPUT: weights（torch.Tensor）は浮動小数点の重み。最後の次元に並ぶ値を1グループとして扱う。
        limit（int）は整数値の上限。INT8では127、INT4では7を使う。
    OUTPUT: （values, scale）のタプルを返す。
        values は weights と同じ shape の torch.int8 テンソル。
        scale は浮動小数点のテンソルで、各グループに1個の値を持つ。
    """

    # weights の最後の次元に沿って最大絶対値を求め、limit で割ってグループごとの scale を決める。
    scale = weights.abs().amax(dim=-1, keepdim=True) / limit

    # scale が 0 のグループでは 1 に置き換え、次の weights / scale でゼロ除算を防ぐ。
    scale = torch.where(scale == 0, 1.0, scale)

    # weights / scale を最も近い整数に丸め、−limit から limit の範囲に収める。
    values = (weights / scale).round().clamp(-limit, limit).to(torch.int8)

    # 呼び出し元に、量子化した値（values、torch.int8）と復元に使う倍率（scale）を返す。
    return values, scale


class Int8Linear(nn.Module):
    """torch.nn.Linear の重みを行ごとにINT8で保存する推論用の層。

    INPUT: 初期化時に、変換元の linear（torch.nn.Linear）を渡す。
    OUTPUT: Int8Linear のインスタンス。
        forward(x) は元の linear(x) と同じ shape のテンソルを返す。
    """

    def __init__(self, linear):
        """linear の重みをINT8に変換し、各行のスケールと一緒に保存する。

        INPUT: linear（torch.nn.Linear）は変換元の層。
            linear.weight の1行が1つの出力に対応する。
        OUTPUT: 戻り値は None。weight_int8、scale、bias をインスタンスのバッファとして登録する。
        """
        super().__init__()

        # linear.weight は（出力数, 入力数）の行列。出力ごとに1行を使って INT8 の scale を計算する。
        values, scale = symmetric_quantize(linear.weight.detach().float(), 127)
        self.register_buffer("weight_int8", values)
        self.register_buffer("scale", scale)

        # linear.bias があれば値をコピーして self.bias に登録し、なければ None を登録する。
        bias = None if linear.bias is None else linear.bias.detach().clone()
        self.register_buffer("bias", bias)

    def restore_weight(self):
        """各行のINT8重みに、その行のスケールを掛ける。

        INPUT: 引数なし。self.weight_int8 と self.scale を使う。
        OUTPUT: 復元した重み（torch.Tensor）を返す。
            shape は (out_features, in_features)。
        """

        # self.weight_int8 の各行に対応する self.scale を掛け、浮動小数点の重みを返す。
        return self.weight_int8 * self.scale

    def forward(self, x):
        """INT8から復元した重みで F.linear() を実行する。

        INPUT: 入力 x（torch.Tensor）。最後の次元のサイズは in_features。
        OUTPUT: F.linear() の結果（torch.Tensor）を返す。最後の次元は out_features、
            それ以外は x と同じ。
        """

        # F.linear() に入力 x、x と同じ dtype に戻した重み、self.bias を渡し、計算結果を返す。
        return F.linear(x, self.restore_weight().to(x.dtype), self.bias)


class Int4Linear(nn.Module):
    """torch.nn.Linear の重みをグループごとに量子化し、2個ずつ1バイトに格納する。

    INPUT: 初期化時に、変換元の linear（torch.nn.Linear）と group_size（int、
        デフォルト64）を渡す。
    OUTPUT: Int4Linear のインスタンス。
        forward(x) は元の linear(x) と同じ shape のテンソルを返す。
    """

    def __init__(self, linear, group_size=64):
        """linear の各行をグループに分け、INT4の重みとスケールを保存する。

        INPUT: linear（torch.nn.Linear）は変換元の層。
            group_size（int）は1グループに含める重みの個数。
        OUTPUT: 戻り値は None。packed_weight（torch.uint8）、scale、
            bias をバッファとして登録する。
            group_size が 1 未満なら ValueError。
        """
        super().__init__()

        # group_size が 0 以下ならグループを作れないため、ValueError を出す。
        if group_size < 1:
            raise ValueError("group_size must be positive")
        self.in_features = linear.in_features
        self.group_size = group_size
        weight = linear.weight.detach().float()

        # weight の列数が group_size の倍数になるように、足りない列だけ右端にゼロを追加する。
        padded = F.pad(weight, (0, -self.in_features % group_size))

        # groups の最後の次元は group_size。各行をこの幅で区切って scale を求める。
        groups = padded.reshape(linear.out_features, -1, group_size)
        values, scale = symmetric_quantize(groups, 7)

        # values を2次元に戻し、元の列数 self.in_features を超える部分を切り落とす。
        values = values.flatten(1)[:, :self.in_features]

        # 各値の下位4ビットを nibbles に残す。列数が奇数なら右端にゼロを足して2個ずつ組にする。
        nibbles = F.pad(values, (0, self.in_features % 2)).to(torch.uint8) & 15

        # 隣り合う2個の値を packed の1バイトにまとめる。左の値が下位4ビット、右の値が上位4ビット。
        packed = nibbles[:, 0::2] | (nibbles[:, 1::2] << 4)
        self.register_buffer("packed_weight", packed)
        self.register_buffer("scale", scale)

        # linear.bias があれば値をコピーして self.bias に登録し、なければ None を登録する。
        bias = None if linear.bias is None else linear.bias.detach().clone()
        self.register_buffer("bias", bias)

    def restore_weight(self):
        """packed_weight の各バイトから2個の整数を取り出し、グループごとのスケールを掛ける。

        INPUT: 引数なし。self.packed_weight、self.scale、self.group_size、
            self.in_features を使う。
        OUTPUT: 復元した重み（torch.Tensor）を返す。
            末尾に補った列を除いた shape は (out_features, in_features)。
        """
        packed = self.packed_weight

        # packed の各バイトから下位4ビット、上位4ビットの順に取り出し、元の列順に並べる。
        values = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
        values = values[:, :self.in_features].to(torch.int8)

        # 4ビットの符号を戻す。例えば 0b1111 は取り出すと 15 なので、16 を引いて −1 に戻す。
        signed = torch.where(values >= 8, values - 16, values)
        padded = F.pad(signed, (0, -self.in_features % self.group_size))

        # signed に末尾のゼロを補った padded を、量子化時と同じグループに分ける。
        groups = padded.reshape(*self.scale.shape[:2], self.group_size)

        # groups に self.scale を掛け、元の列数 self.in_features までを返す。
        return (groups * self.scale).flatten(1)[:, :self.in_features]

    def forward(self, x):
        """INT4から復元した重みで F.linear() を実行する。

        INPUT: 入力 x（torch.Tensor）。最後の次元のサイズは in_features。
        OUTPUT: F.linear() の結果（torch.Tensor）を返す。最後の次元は out_features、
            それ以外は x と同じ。
        """

        # F.linear() に入力 x、x と同じ dtype に戻した重み、self.bias を渡し、計算結果を返す。
        return F.linear(x, self.restore_weight().to(x.dtype), self.bias)
