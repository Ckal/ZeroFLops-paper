@echo off
setlocal

python -u liar_test.py --feat runs\r14_base_s0_best.pt || goto :error
python -u liar_test.py --feat runs\r14_lie2_s0_best.pt || goto :error
python -u liar_test.py --feat runs\r14_doubt_lie_s0_best.pt || goto :error

python -u workspace.py --feat runs\silver_best.pt runs\gold_best.pt --k 50 --windows 96 --out runs\workspace_k50 || goto :error
python -u workspace.py --feat runs\r14_base_s0_best.pt runs\r14_intent_s0_best.pt --windows 96 --out runs\workspace_intent || goto :error
python -u workspace.py --feat runs\r14_base_s0_step2000.pt runs\r14_base_s0_step4000.pt runs\r14_base_s0_step8000.pt runs\r14_base_s0_step12000.pt runs\r14_base_s0_step20000.pt --windows 96 --out runs\workspace_birth || goto :error

python -u ab.py r15.txt --folder ab_r14 --prefix r14 || goto :error
python -u make_late.py --from runs\gold_step400000.pt || goto :error
python -u ab.py late.txt --folder ab_late --prefix late || goto :error

echo.
echo All done!
pause
exit /b 0

:error
echo.
echo A script failed! Check the error message above.
pause
exit /b 1
