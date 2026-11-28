# Week 5 チケット分類評価

WindowsのCPUで英語チケット500件を分類し、Qwen2.5-3B-InstructのFP16・自作INT8・自作INT4を比較する。開発方針とモデルを選定した経緯は [AGENTS.md](AGENTS.md) にある。

## 別PCへのセットアップ

PowerShellでリポジトリ直下から実行する。元のPCのPythonは3.14.10（64 bit）。ピークメモリの測定にWindowsのワーキングセットを使用する。

~~~powershell
py -3.14 -m venv slm_eval/.venv
& ./slm_eval/.venv/Scripts/python.exe -m pip install -r slm_eval/requirements.txt
~~~

## 別途配置するファイル

元の研修環境または研修資料を共有できる経路から、次の相対パスにコピーする。ファイル名はコードから参照する。

| 用途 | リポジトリ直下からのパス |
|---|---|
| 入力 | data/tickets_500.csv |
| Qwen FP16・分割1 | models/qwen/01_qwen2.5-3b-instruct-fp16-00001-of-00002.gguf |
| Qwen FP16・分割2 | models/qwen/02_qwen2.5-3b-instruct-fp16-00002-of-00002.gguf |
| Llama比較・CLI再開テスト | models/llama/02_Llama-3.2-3B-Instruct-f16.gguf |
| 課題の確認用 | docs/Week05_Problem_Statement.pdf、docs/Week05_Problem_Statement_ja.pdf |

CSVの列は ticket_id、subject、description、true_category。元の英語本文と行順を維持する。Qwen評価は分割FP16の両方を読み、そこからINT8・INT4を個別に作る。配布元URLは未確認。コピー後は次のSHA256と照合できる。

~~~powershell
Get-FileHash -Algorithm SHA256 models/qwen/*fp16*, models/llama/*f16*
~~~

| ファイル | SHA256 |
|---|---|
| Qwen 分割1 | ABFBD7569B55DE1549C95B052A8E933556E28676607DEE3E4EE87920C005AC71 |
| Qwen 分割2 | F54C631133D77AFA1B5E206CCA90196652269BE3E8992ADB8289C6297AFDD476 |

| Llama FP16 | B5EBE8FBB5AB5F05AAA056948668C5F7443DF9D0883497F1D9C05F57FB8EA6CD |

## テストと評価

全テストを実行する前にCSVとLlama FP16を配置する。Qwenの500件評価は次の2行目で開始する。

~~~powershell
& ./slm_eval/.venv/Scripts/python.exe -B -m pytest -q slm_eval/tests
& ./slm_eval/.venv/Scripts/python.exe -B slm_eval/runs/qwen-500/run.py
~~~

Qwenは各版を別プロセスで順に実行する。結果は1件ごとに slm_eval/runs/qwen-500/results.sqlite3 に保存し、全版終了後、同じ場所に results.xlsx を生成する。Llamaの評価入口は slm_eval/src/evaluate.py。

同一PC・同一条件なら、同じコマンドで未処理分から再開できる。再開判定には入力、コード、ライブラリの版、モデルファイルのサイズと更新日時を使う。別PCで速度とメモリを比較するときは、新規の評価として全件を実行する。過去の20問比較を参照する場合は、元PCの slm_eval/runs/paired-fp16.xlsx を研修資料と同じ経路で移す。

