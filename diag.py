"""diag.py - collect what decides platinum's settings into one file to paste (runs\\now\\diag.txt)."""
import glob, os

out = []
def tail(path, n):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        out.append(f"\n--- {path} (last {min(n, len(lines))} of {len(lines)} lines)")
        out.extend(lines[-n:])
    except OSError as e:
        out.append(f"\n--- {path}: {e}")

out.append("CONSOLIDATION")
for p in sorted(glob.glob(os.path.join("runs", "now", "consolidation_*.txt"))):
    tail(p, 30)
out.append("\nKNOWLEDGE RESULTS")
for p in sorted(glob.glob(os.path.join("runs", "knowledge", "**", "results*.md"), recursive=True)):
    tail(p, 60)
out.append("\nGOLD LOG")
for p in sorted(glob.glob(os.path.join("runs", "gold*.csv"))):
    tail(p, 40)
text = "\n".join(out)
os.makedirs(os.path.join("runs", "now"), exist_ok=True)
with open(os.path.join("runs", "now", "diag.txt"), "w", encoding="utf-8") as f:
    f.write(text)
print(text)
