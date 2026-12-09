@echo off
REM shock.bat - the "read it backwards for a while" test. About one hour, small model.
REM   Start: the round-14 base model at step 20000 (runs\r14_base_s0_step20000.pt).
REM   A  (control)  20000 more steps, normal text.
REM   B1 (shock)     5000 steps on the text read BACKWARDS (the memory does not fit it: it is noise too)
REM   B2 (recovery) 15000 steps normal text again.
REM   Same total steps for A and B. Compare: best val of A vs best val of B2 (and B1: how much was lost).
REM   Both arms restart the learning rate - so A also tells what a plain restart does.
cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
call .venv-c4\Scripts\activate.bat
if not exist runs\shock mkdir runs\shock
if not exist data\enwik8.train.rev python reverse.py data\enwik8.train

set COMMON=--val_file data/enwik8.valid --load_hard runs\ab_w6lm1_hard.pt --d 512 --layers 8 --heads 8 --ctx 512 --batch 32 --lr 0.00045 --warmup 500 --dropout 0.2 --rope --arch modern --hard_feature --words --cache --cache_keep 8 --doc_hist 8192 --cache_orders 2,3,4,5,6,8,10,12,16,24 --mem_drop 0.05 --eval_every 1000 --patience 0 --sample 0 --inject 6,7,8 --inject_mode gate --gate_pos 1 --out_mix 1 --mtp 4 --ema 0.999 --senses 1 --class_cache 1 --wd_skip_1d 1 --final_eval_windows 512 --out runs\shock

echo == A: control %time%
python hard_residual_lm.py --data data/enwik8.train --init runs\r14_base_s0_step20000.pt --steps 20000 --snapshot_every 5000 --tag A_ctrl %COMMON% > runs\shock\A_ctrl.log 2>&1
echo == B1: backwards %time%
python hard_residual_lm.py --data data/enwik8.train.rev --foreign_tables 1 --init runs\r14_base_s0_step20000.pt --steps 5000 --snapshot_every 5000 --tag B1_rev %COMMON% > runs\shock\B1_rev.log 2>&1
echo == B2: forwards again %time%
python hard_residual_lm.py --data data/enwik8.train --init runs\shock\B1_rev_step5000.pt --steps 15000 --snapshot_every 5000 --tag B2_after %COMMON% > runs\shock\B2_after.log 2>&1
echo == done %time%
findstr /C:"best val BPC" runs\shock\*.log
