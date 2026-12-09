"""reverse.py - write a byte-reversed copy of a text file (the whole file read backwards).

  python reverse.py data\\enwik8.train            -> data\\enwik8.train.rev
"""
import sys

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else src + ".rev"
with open(src, "rb") as f:
    b = f.read()
with open(dst, "wb") as f:
    f.write(b[::-1])
print(f"{src} ({len(b):,} bytes) -> {dst}, read backwards. First bytes now: {b[::-1][:60]!r}")
