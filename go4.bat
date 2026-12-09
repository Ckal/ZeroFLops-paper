@echo off
REM go4.bat - run it in a SECOND window while platinum keeps training (small models; platinum
REM slows down a little meanwhile, that is fine).
REM   1. think world, version 2 (questions say their kind before the answer; bridge before the window)
REM   2. timeline of gold's snapshots (the KPIs beyond loss)
REM Results: runs\now\think2_*.txt and runs\now\timeline_gold.txt - paste them to Claude.
cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
call .venv-c4\Scripts\activate.bat
if not exist runs\now mkdir runs\now

echo == 1. think world v2 %time%
if not exist data\think2\memory.txt python thinkworld.py make --out data/think2
python ab.py think2_mem.txt --folder ab_think2_mem --prefix think2m
if not exist runs\think2_edit_hard.pt python hard_residual_lm.py --mode hard --data data/think2/memory_edit.txt --val_file data/think2/valid.txt --words --fine_classes --cache --order 6 --long_min 1 --classes_from runs/ab_think2mem_hard.pt --tag think2_edit --out runs --sample 0
python thinkworld.py score --data data/think2 --feat runs\think2m_alone_s0_best.pt runs\think2m_base_s0_best.pt runs\think2m_related_s0_best.pt runs\think2m_closure_s0_best.pt runs\think2m_intent_s0_best.pt > runs\now\think2_mem.txt 2>&1
python thinkworld.py score --data data/think2 --edit --feat runs\think2m_base_s0_best.pt runs\think2m_related_s0_best.pt runs\think2m_closure_s0_best.pt > runs\now\think2_edit.txt 2>&1
python ab.py think2_book.txt --folder ab_think2_book --prefix think2b
python thinkworld.py score --data data/think2 --book --feat runs\think2b_base_s0_best.pt runs\think2b_layers8_s0_best.pt runs\think2b_wide_s0_best.pt > runs\now\think2_book.txt 2>&1
python thinkworld.py score --data data/think2 --book --feat "runs\think2b_grok_wd1_s0_step*.pt" > runs\now\think2_grok_wd1.txt 2>&1
python thinkworld.py score --data data/think2 --book --feat "runs\think2b_grok_wd01_s0_step*.pt" > runs\now\think2_grok_wd01.txt 2>&1

echo == 2. gold timeline %time%
python timeline.py --feat "runs\gold_step*.pt" runs\gold_best.pt > runs\now\timeline_gold.txt 2>&1

type runs\now\think2_mem.txt runs\now\think2_edit.txt runs\now\think2_book.txt runs\now\think2_grok_wd1.txt runs\now\think2_grok_wd01.txt runs\now\timeline_gold.txt
echo == all done %time%
