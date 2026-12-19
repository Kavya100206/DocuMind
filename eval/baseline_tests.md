=== DocuMind Baseline Test Run ===
Date: 2026-12-19
Branch: retrieval-eval

--- Check for tests/ directory ---
ls: tests/: No such file or directory

--- Search repo for *test* files (excluding .git and venv) ---
./docs/TESTING.md
./eval/baseline_tests.txt

--- git ls-files '*test*' ---

--- Check venv layout (Windows vs POSIX) ---
total 8
drwx------   7 kavya  staff   224  8 Jul 19:22 .
drwx------@ 22 kavya  staff   704 19 Dec 18:19 ..
drwx------   3 kavya  staff    96  8 Jul 19:02 Include
drwx------   3 kavya  staff    96  8 Jul 19:02 Lib
-rwx------   1 kavya  staff    91 17 Feb  2026 pyvenv.cfg
drwx------  56 kavya  staff  1792  8 Jul 19:22 Scripts
drwx------   3 kavya  staff    96  8 Jul 19:22 share

--- Check Python / pytest ---
Python 3.11.16
/opt/homebrew/opt/python@3.11/bin/python3.11: No module named pytest

--- Run pytest via /Users/kavya/Library/Python/3.9/bin/pytest ---
============================= test session starts ==============================
platform darwin -- Python 3.9.6, pytest-8.4.2, pluggy-1.6.0
rootdir: /Users/kavya/Documents/SCALER/Projects/DocuMind
plugins: anyio-4.12.1
collected 0 items

============================ no tests ran in 0.01s =============================
