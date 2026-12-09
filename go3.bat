@echo off
REM go3.bat - start it AFTER round 17 has finished (it needs the GPU alone for fair timing).
REM   1. the reasoning benchmark (thinkworld.py): about 5-6 hours of small models
REM      MEM  - facts only in the memory; seen vs held-out chains; the shortcut on purpose;
REM             then the redirect test (the same frozen models with an EDITED memory)
REM      BOOK - facts in the text, fresh names in every note; 4 hops never trained;
REM             the grokking test (small set, long training, weight decay 1.0 vs 0.1)
REM   2. platinum (about 1.5 days)
REM Results: runs\now\think_*.txt   - paste them to Claude.
cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
call .venv-c4\Scripts\activate.bat
if not exist runs\now mkdir runs\now

echo == 1. the think world %time%
if not exist data\think\memory.txt python thinkworld.py make
python ab.py think_mem.txt --folder ab_think_mem --prefix thm
if not exist runs\thk_edit_hard.pt python hard_residual_lm.py --mode hard --data data/think/memory_edit.txt --val_file data/think/valid.txt --words --fine_classes --cache --order 6 --long_min 1 --classes_from runs/ab_thkmem_hard.pt --tag thk_edit --out runs --sample 0
python thinkworld.py score --feat runs\thm_alone_s0_best.pt runs\thm_base_s0_best.pt runs\thm_related_s0_best.pt runs\thm_closure_s0_best.pt runs\thm_intent_s0_best.pt > runs\now\think_mem.txt 2>&1
python thinkworld.py score --edit --feat runs\thm_base_s0_best.pt runs\thm_related_s0_best.pt runs\thm_intent_s0_best.pt > runs\now\think_edit.txt 2>&1
python ab.py think_book.txt --folder ab_think_book --prefix thb
python thinkworld.py score --book --feat runs\thb_base_s0_best.pt runs\thb_layers8_s0_best.pt runs\thb_wide_s0_best.pt > runs\now\think_book.txt 2>&1
python thinkworld.py score --book --feat "runs\thb_grok_wd1_s0_step*.pt" > runs\now\think_grok_wd1.txt 2>&1
python thinkworld.py score --book --feat "runs\thb_grok_wd01_s0_step*.pt" > runs\now\think_grok_wd01.txt 2>&1
type runs\now\think_mem.txt runs\now\think_edit.txt runs\now\think_book.txt

echo == 2. platinum %time%
python hard_residual_lm.py --data data/enwik8.train --val_file data/enwik8.valid --test_file data/enwik8.test --load_hard runs\ab_w6lm1_hard.pt --d 512 --layers 8 --heads 8 --ctx 1024 --batch 16 --steps 800000 --lr 0.0004 --warmup 2000 --dropout 0.3 --rope --arch modern --hard_feature --words --cache --cache_keep 8 --doc_hist 8192 --cache_orders 2,3,4,5,6,8,10,12,16,24 --class_cache 1 --senses 1 --mem_drop 0.05 --ctx_warmup 64,128,256,512 --ctx_warmup_frac 0.05 --inject 6,7,8 --inject_mode gate --gate_pos 1 --out_mix 1 --mtp 4 --ema 0.999 --wd_skip_1d 1 --wide_mlp 2.5 --intent 0.1 --intent_anneal 0.03,0.06 --related 2 --related_bytes 2048 --rcache_min 6 --age 4,8 --dense 2000,20000 --snapshot_every 50000 --eval_every 5000 --save_every 1 --patience 0 --slide_eval --sample 0 --tag platinum --out runs --resume
echo == all done %time%
