@echo off
REM go.bat - everything in the right order, one after the other, unattended.
REM   1. the longer document memory for gold (validation only, a few evals)
REM   2. round 16 (the long part; safe to stop and start again - finished runs are skipped)
REM   3. the consolidation curve (deletion test on gold's snapshots)
REM Start it from the project folder:   go.bat
REM Logs of steps 1 and 3: runs\now\   Results of round 16: ab_r14\results.md

cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
call .venv-c4\Scripts\activate.bat
if not exist runs\now mkdir runs\now

echo == 1. longer document memory (validation) %time%
python hard_residual_lm.py --mode eval --ckpt runs\gold_best.pt --data data\enwik8.train --val_file data\enwik8.valid > runs\now\hist_8192.txt 2>&1
python hard_residual_lm.py --mode eval --ckpt runs\gold_best.pt --data data\enwik8.train --val_file data\enwik8.valid --eval_doc_hist 16384 > runs\now\hist_16384.txt 2>&1
python hard_residual_lm.py --mode eval --ckpt runs\gold_best.pt --data data\enwik8.train --val_file data\enwik8.valid --eval_doc_hist 32768 > runs\now\hist_32768.txt 2>&1
python hard_residual_lm.py --mode eval --ckpt runs\gold_best.pt --data data\enwik8.train --val_file data\enwik8.valid --eval_doc_hist 65536 > runs\now\hist_65536.txt 2>&1
python hard_residual_lm.py --mode eval --ckpt runs\gold_best.pt --data data\enwik8.train --val_file data\enwik8.valid --eval_doc_hist 32768 --eval_cache_keep 16 > runs\now\hist_32768_keep16.txt 2>&1
findstr /C:"MODEL" runs\now\hist_*.txt

echo == 2. round 16 %time%
python ab.py r16.txt --folder ab_r14 --prefix r14

echo == 3. consolidation curve %time%
for %%S in (50000 100000 400000) do (
  if exist runs\gold_step%%S.pt python knowledge_test.py --ckpt runs\gold_step%%S.pt --small "" > runs\now\consolidation_%%S.txt 2>&1
)
python knowledge_test.py --ckpt runs\gold_best.pt --small "" > runs\now\consolidation_best.txt 2>&1

echo == all done %time%
