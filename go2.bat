@echo off
REM go2.bat - everything in the right order, unattended.
REM   1. diagnosis (seconds): consolidation results + the end of gold's log -> runs\now\diag.txt
REM   2. look (minutes): did the asking gate open, did the annealed shape stay
REM   3. shock.bat (about 1 hour): the backwards test
REM   4. round 17 (1.5-2 days): stop it any time with Ctrl+C - finished runs are kept,
REM      run "python ab.py r17.txt --folder ab_r17 --prefix r17" later to go on.
REM Platinum is NOT started here: it waits for the diagnosis (it decides the dropout).
REM Needs in the project folder: diag.py, shock.bat, reverse.py, r17.txt (the latest versions).

cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
call .venv-c4\Scripts\activate.bat
if not exist runs\now mkdir runs\now

echo == 1. diagnosis %time%
python diag.py


echo == 2. look %time%
python -c "import torch; s=torch.load('runs/r14_ira_ask_s0_best.pt', weights_only=False)['model']; [print(k, round(v.float().norm().item(), 3)) for k, v in s.items() if 'ask_in' in k or 'intent_head' in k or k.endswith('extra.weight')]" > runs\now\ask_gate.txt 2>&1
type runs\now\ask_gate.txt
python workspace.py --feat runs\r14_ira_anneal_s0_step4000.pt runs\r14_ira_anneal_s0_step8000.pt runs\r14_ira_anneal_s0_step20000.pt runs\r14_base_s0_step4000.pt runs\r14_base_s0_step20000.pt --out ws_anneal > runs\now\ws_anneal.txt 2>&1

echo == 3. shock %time%
call shock.bat

echo == 4. round 17 %time%
cd /d C:\Users\Chris4K\projects\ZeroFLops-paper
python ab.py r17.txt --folder ab_r17 --prefix r17
echo == all done %time%
