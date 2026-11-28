"""模擬回答を使い、途中再開からExcelの読み戻しまでを検証する。"""

import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, call

import pytest
from openpyxl import load_workbook

from evaluate import (
    COLUMNS, CSV_FILE, VARIANTS, evaluate_variant, export, prepare,
    read_tickets, run_signature,
)


def test_resume_score_and_export(tmp_path):
    """推論が中断した実行を再開し、3種類の集計結果を検証する。

    INPUT: tmp_path（Path）はテスト用の保存先。
    OUTPUT: 戻り値は None。Excelの明細・集計値を検証する。
    """
    path = tmp_path / "results.sqlite3"
    tickets = [
        dict(ticket_id=str(i), subject=f"s{i}", description=f"d{i}",
             true_category=label)
        for i, label in enumerate(["device", "network", "other", "billing"])
    ]
    loader = Mock(return_value=("model", "tokenizer", 0, 0, 2_000_000))
    answers = [" Device\n", "account", "=1+1", ""]
    fail = Mock(side_effect=[answers[0], RuntimeError("interrupted")])
    with closing(sqlite3.connect(path)) as db:
        prepare(db, "same conditions")
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluate_variant(path, "base", tickets, loader, fail)

    # 先頭の回答は確定済み。再開時は2件目の件名・本文から渡す。
    resume = Mock(side_effect=answers[1:])
    evaluate_variant(path, "base", tickets, loader, resume)
    assert resume.call_args_list == [
        call("model", "tokenizer", f"s{i}", f"d{i}") for i in (1, 2, 3)
    ]
    loader.reset_mock()
    evaluate_variant(path, "base", tickets, loader, Mock())
    loader.assert_not_called()
    for variant in ("int8", "int4"):
        predict = Mock(side_effect=answers)
        evaluate_variant(path, variant, tickets, loader, predict)
    with closing(sqlite3.connect(path)) as db:
        prepare(db, "same conditions")
        with pytest.raises(ValueError, match="Settings changed"):
            prepare(db, "different conditions")
        db.execute("UPDATE results SET seconds=2")
        db.commit()
        export(db, tickets, tmp_path / "results.xlsx")
    book = load_workbook(tmp_path / "results.xlsx")
    try:
        details = list(book["results"].values)
        assert book.sheetnames == ["results", "summary"]
        assert details[0] == COLUMNS and len(details) == 13
        assert details[1][3:6] == ("device", "yes", " Device\n")
        assert details[2][3:6] == ("account", "no", "account")
        assert details[3][3:6] == (None, "no", "=1+1")
        assert book["results"]["F4"].data_type == "s"
        assert details[4][3:5] == (None, "no")
        header, *summary = book["summary"].values
        assert [r[0] for r in summary] == list(VARIANTS)
        for row in summary:
            values = dict(zip(header, row))
            assert row[1:5] == (0.25, 2, 2, 2)
            assert values["device_accuracy"] == 1
            assert values["network_accuracy"] == 0
            assert values["account_accuracy"] is None
            assert values["account_average_seconds"] is None
            assert values["billing_average_seconds"] == 2
    finally:
        book.close()


def test_csv_validation(tmp_path):
    """指定件数とIDをモデルのロード前に検証する。

    INPUT: tmp_path（Path）に同じIDを持つチケットを2件書く。
    OUTPUT: 戻り値は None。不足・重複・0件に対する ValueError を確認する。
    """
    path = tmp_path / "tickets.csv"
    path.write_text(
        "ticket_id,subject,description,true_category\n"
        "1,a,b,device\n1,c,d,other\n", encoding="utf8"
    )
    assert read_tickets(path, 1)[0]["true_category"] == "device"
    for limit in (0, 2, 3):
        with pytest.raises(ValueError):
            read_tickets(path, limit)


def test_cli_resumes_complete_checkpoint(tmp_path):
    """模擬回答を保存した後、実際のCLIからExcelを再生成する。

    INPUT: tmp_path（Path）はSQLiteとExcelを保存するテスト専用の場所。
    OUTPUT: 戻り値は None。3プロセスが終了し、Excelに3件出力されることを確認する。
    """
    tickets = read_tickets(CSV_FILE, 1)
    path = tmp_path / "results.sqlite3"
    with closing(sqlite3.connect(path)) as db:
        prepare(db, run_signature(tickets))
    loader = Mock(return_value=("model", "tokenizer", 0, 0, 100))

    # テスト専用の模擬回答を保存しておくと、再開時に実モデルを読む必要がない。
    for variant in VARIANTS:
        evaluate_variant(path, variant, tickets, loader, Mock(
            return_value="invalid mock answer"
        ))
    script = Path(__file__).resolve().parents[1] / "src" / "evaluate.py"
    subprocess.run(
        [sys.executable, "-B", script, "--limit", "1", "--output", tmp_path],
        check=True,
    )
    book = load_workbook(tmp_path / "results.xlsx", read_only=True)
    try:
        assert book["results"].max_row == 4
        assert book["summary"].max_row == 4
    finally:
        book.close()
