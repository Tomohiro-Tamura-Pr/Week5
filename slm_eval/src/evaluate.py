"""同じチケットを3種類のモデルで分類し、途中結果とExcelを保存する。"""

import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import closing
from importlib.metadata import version
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import psutil
from filelock import FileLock
from openpyxl import Workbook

from classify_one import CSV_FILE, MODEL_FILE, classify, load_variant


VARIANTS = ("base", "int8", "int4")
CATEGORIES = ("network", "device", "billing", "account", "other")
COLUMNS = (
    "ticket_id", "true_category", "variant", "predicted_category",
    "correct", "raw_output", "seconds",
)


def read_tickets(path, limit):
    """評価するチケットをCSVの先頭から順番に読み込む。

    INPUT: path（Path）はCSVの場所、limit（int）は評価件数。
    OUTPUT: 各行を辞書にしたリスト。件数不足やIDの重複は ValueError。
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        tickets = list(csv.DictReader(file))[:limit]

    # 指定した件数を全モデルで評価できるか、ロード前に確認する。
    if limit < 1 or len(tickets) != limit:
        raise ValueError(f"CSV cannot supply {limit} tickets")
    ids = set()

    # 保存済み行との照合に使うIDと、分類・採点に必要な列を確認する。
    for ticket in tickets:
        key = ticket["ticket_id"]
        if not key or key in ids:
            raise ValueError(f"Missing or duplicate ticket_id: {key!r}")
        if ticket["true_category"] not in CATEGORIES:
            raise ValueError(f"Invalid true_category: {key}")
        if ticket.get("subject") is None or ticket.get("description") is None:
            raise ValueError(f"Missing ticket text: {key}")
        ids.add(key)
    return tickets


def run_signature(tickets):
    """途中結果と今回の評価条件を照合するための識別子を作る。

    INPUT: tickets（list[dict]）は評価する順番に並べたCSVの行。
    OUTPUT: 入力、モデル、推論コード、ライブラリに対応する文字列。
    """
    stat = MODEL_FILE.stat()
    settings = [
        tickets, MODEL_FILE.name, stat.st_size, stat.st_mtime_ns,
        version("torch"), version("transformers"), version("gguf"),
    ]
    digest = hashlib.sha256(json.dumps(settings).encode())

    # プロンプト・生成条件や量子化コードが変わった場合も別の実行とみなす。
    for name in ("classify_one.py", "quantized_linear.py", "evaluate.py"):
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


def prepare(db, signature):
    """途中保存用のテーブルを用意し、前回の実行条件を確認する。

    INPUT: db（sqlite3.Connection）と実行条件の signature（str）。
    OUTPUT: 戻り値は None。条件が異なる場合は ValueError。
    """
    db.executescript("""
        CREATE TABLE IF NOT EXISTS config (signature TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS results (
            ticket_id TEXT, true_category TEXT, variant TEXT,
            predicted_category TEXT, correct TEXT, raw_output TEXT,
            seconds REAL, PRIMARY KEY (variant, ticket_id)
        );
        CREATE TABLE IF NOT EXISTS metrics (
            variant TEXT PRIMARY KEY, model_bytes INTEGER, peak INTEGER
        );
    """)
    previous = db.execute("SELECT signature FROM config").fetchone()

    # 違う条件の結果を混ぜず、既存の測定値も保持する。
    if previous and previous[0] != signature:
        raise ValueError("Settings changed. Choose a new --output directory.")
    with db:
        db.execute("INSERT OR IGNORE INTO config VALUES (?)", (signature,))


def evaluate_variant(path, variant, tickets, loader=load_variant,
                     predict=classify):
    """モデルを1回だけロードし、未処理のチケットを順番に分類する。

    INPUT: path（Path）はSQLiteファイル、variant（str）はモデルの種類、
        tickets は入力行。loader と predict はテストで模擬関数に替えられる。
    OUTPUT: 戻り値は None。回答・採点結果・測定値を1件ずつ確定する。
    """
    with closing(sqlite3.connect(path, timeout=120)) as db:
        done = {row[0] for row in db.execute(
            "SELECT ticket_id FROM results WHERE variant=?", (variant,)
        )}
        pending = [t for t in tickets if t["ticket_id"] not in done]

        # 全件保存済みなら、数GBのモデルを開かずに終了する。
        if not pending:
            return
        model, tokenizer, _, _, size = loader(variant)
        process = psutil.Process()

        # モデルに渡すのは件名と本文だけ。回答の生成後に正解と照合する。
        for ticket in pending:
            start = perf_counter()
            raw = predict(model, tokenizer, ticket["subject"],
                          ticket["description"])
            seconds = perf_counter() - start
            category = raw.strip().lower()
            predicted = category if category in CATEGORIES else None
            truth = ticket["true_category"]
            correct = "yes" if predicted == truth else "no"
            row = (ticket["ticket_id"], truth, variant, predicted,
                   correct, raw, seconds)

            # 回答とメモリ測定値を同時に確定し、再開時の二重計上を防ぐ。
            with db:
                db.execute("INSERT INTO results VALUES (?,?,?,?,?,?,?)", row)
                db.execute("""
                    INSERT INTO metrics VALUES (?,?,?)
                    ON CONFLICT(variant) DO UPDATE SET
                        peak=max(metrics.peak, excluded.peak)
                """, (variant, size, process.memory_info().peak_wset))


def totals(rows):
    """同じ集計対象に属するチケットの正解率と平均秒数を求める。

    INPUT: rows（list[tuple]）の各行は COLUMNS 順の測定結果。
    OUTPUT: 正解率と平均秒数の組。該当するチケットがなければ両方 None。
    """
    if not rows:
        return None, None
    accuracy = sum(row[4] == "yes" for row in rows) / len(rows)
    return accuracy, sum(row[6] for row in rows) / len(rows)


def export(db, tickets, destination):
    """全件の保存を確認し、results と summary をExcelに書き出す。

    INPUT: db はSQLite接続、tickets は入力行、destination は出力先のPath。
    OUTPUT: 戻り値は None。完成したブックで出力先を更新する。
    """
    book = Workbook()
    details = book.active
    details.title = "results"
    details.append(COLUMNS)
    summary = book.create_sheet("summary")
    header = ["variant", "accuracy", "average_seconds", "invalid_answers",
              "model_MB", "peak_process_MiB"]

    # 各カテゴリに正解率と平均秒数の2列を割り当てる。
    for category in CATEGORIES:
        header.extend([f"{category}_accuracy", f"{category}_average_seconds"])
    summary.append(header)

    # 入力CSVの順番で明細を並べ、モデルごとに集計する。
    for variant in VARIANTS:
        saved = {r[0]: r for r in db.execute(
            "SELECT * FROM results WHERE variant=?", (variant,)
        )}
        rows = [saved[t["ticket_id"]] for t in tickets]
        for row in rows:
            details.append(row)

            # 先頭が「=」の生の回答も、Excelの数式に変えず文字列で保存する。
            details.cell(details.max_row, 6).data_type = "s"
        size, peak = db.execute(
            "SELECT model_bytes, peak FROM metrics WHERE variant=?", (variant,)
        ).fetchone()
        values = [variant, *totals(rows), sum(r[3] is None for r in rows),
                  size / 1_000_000, peak / 2**20]
        for category in CATEGORIES:
            values.extend(totals([r for r in rows if r[1] == category]))
        summary.append(values)

    # 書き込み中に失敗しても、前回完成したExcelを保持する。
    with NamedTemporaryFile(dir=destination.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        book.save(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
        book.close()


def main():
    """評価件数を指定して3種類のモデルを別プロセスで順番に実行する。

    INPUT: --limit は件数（既定500）、--output は途中結果とExcelの保存先。
    OUTPUT: 戻り値は None。results.sqlite3 と results.xlsx を保存する。
    """
    parser = argparse.ArgumentParser(
        description="Evaluate local model variants and write results.xlsx."
    )
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    tickets = read_tickets(CSV_FILE, args.limit)
    output = args.output or (
        Path(__file__).resolve().parents[1] / "runs" / f"llama-{args.limit}"
    )
    output.mkdir(parents=True, exist_ok=True)
    path = output / "results.sqlite3"

    # 同じ保存先を使うCLIが同時にモデルをロードするのを防ぐ。
    with FileLock(output / "evaluation.lock", timeout=0):
        with closing(sqlite3.connect(path)) as db:
            prepare(db, run_signature(tickets))

        # join() でモデルの終了を待ってから次のプロセスを起動する。
        for variant in VARIANTS:
            process = get_context("spawn").Process(
                target=evaluate_variant, args=(path, variant, tickets)
            )
            process.start()
            try:
                process.join()
            except KeyboardInterrupt:
                process.terminate()
                process.join()
                raise
            if process.exitcode:
                raise SystemExit(f"{variant} stopped: {process.exitcode}")
        with closing(sqlite3.connect(path)) as db:
            export(db, tickets, output / "results.xlsx")
    print(output / "results.xlsx")


if __name__ == "__main__":
    main()
