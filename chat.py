import urllib.request
import json
import re
import os
import sys
import subprocess
import torch
import torch.nn.functional as F

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================
BASE_CKPT = os.path.join("runs", "gold_best.pt")
HARD_FILE = os.path.join("runs", "ab_w6lm1_hard.pt")
TRAIN_TXT = os.path.join("data", "demo_chat_train.txt")
VAL_TXT   = os.path.join("data", "demo_chat_val.txt")
CHAT_CKPT = os.path.join("runs", "gold_chat_demo.pt")

NUM_SAMPLES = 500
FINETUNE_STEPS = 1500
BATCH_SIZE = 16
SEQ_LEN = 256
LR = 2e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

API_URL = (
    f"https://huggingface.co?"
    f"dataset=rajpurkar%2Fsquad&config=plain_text&split=train&offset=0&length={NUM_SAMPLES}"
)

# ==============================================================================
# 2. DOWNLOAD & FORMAT WIKIPEDIA Q&A DATA
# ==============================================================================
def clean_ascii(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text.encode("ascii", errors="ignore").decode("ascii")

def prepare_data():
    if os.path.exists(TRAIN_TXT) and os.path.exists(VAL_TXT):
        print(f"[Data] Using existing {TRAIN_TXT} and {VAL_TXT}")
        return

    os.makedirs("data", exist_ok=True)
    print(f"[Data] Downloading {NUM_SAMPLES} Wikipedia Q&A pairs from SQuAD...")
    req = urllib.request.Request(API_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    turns = []
    for item in payload.get("rows", []):
        row = item.get("row", {})
        q = clean_ascii(row.get("question", ""))
        answers = row.get("answers", {}).get("text", [])
        if not q or not answers:
            continue
        ans = clean_ascii(answers[0])
        if not ans.endswith((".", "!", "?")):
            ans += "."
        turns.append(f"User: {q}\nBot: {ans}\n")

    split = int(len(turns) * 0.9)
    with open(TRAIN_TXT, "w", encoding="utf-8") as f:
        f.write("".join(turns[:split]))
    with open(VAL_TXT, "w", encoding="utf-8") as f:
        f.write("".join(turns[split:]))

    print(f"[Data] Saved {split} train pairs & {len(turns) - split} val pairs.")

# ==============================================================================
# 3. FINE-TUNE USING YOUR EXISTING SCRIPT (OR DIRECT PYTORCH LOOP)
# ==============================================================================
def finetune_model():
    print(f"\n[Train] Fine-tuning {BASE_CKPT} on {TRAIN_TXT}...")
    
    # Inspect hard_residual_lm.py CLI flags first to run native training if supported
    help_out = subprocess.run(
        [sys.executable, "hard_residual_lm.py", "--help"],
        capture_output=True, text=True
    ).stdout

    # Build native CLI command matching your earlier eval invocation style
    cmd = [
        sys.executable, "hard_residual_lm.py",
        "--mode", "train",
        "--ckpt", BASE_CKPT,
        "--load_hard", HARD_FILE,
        "--data", TRAIN_TXT,
        "--val_file", VAL_TXT,
        "--tag", "gold_chat_demo"
    ]
    # Append common step/lr flags if present in your script's --help
    if "--max_steps" in help_out:
        cmd += ["--max_steps", str(FINETUNE_STEPS)]
    elif "--steps" in help_out:
        cmd += ["--steps", str(FINETUNE_STEPS)]
    if "--lr" in help_out:
        cmd += ["--lr", str(LR)]

    print("[Train] Running command:\n  " + " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print("\n[!] Native CLI returned non-zero exit code. Check --help flags above and adjust `cmd`.")
        sys.exit(1)

# ==============================================================================
# 4. GENERATE CHAT SAMPLES & INTERACTIVE LOOP
# ==============================================================================
@torch.no_grad()
def generate_reply(model, prompt: str, max_new_bytes: int = 180, temp: float = 0.55, top_p: float = 0.85) -> str:
    """Autoregressive byte-level sampling stopping at newline/next User turn."""
    model.eval()
    context = list(prompt.encode("ascii", errors="ignore"))
    x = torch.tensor([context], dtype=torch.long, device=DEVICE)

    generated = bytearray()
    for _ in range(max_new_bytes):
        # Crop to model's max context if needed
        x_cond = x[:, -512:]
        out = model(x_cond)
        logits = out[0] if isinstance(out, tuple) else out
        logits = logits[:, -1, :] / max(temp, 1e-5)

        # Nucleus (top-p) filtering
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = float("-inf")

        probs = F.softmax(logits, dim=-1)
        next_byte = torch.multinomial(probs, num_samples=1)
        b_val = next_byte.item()
        generated.append(b_val)
        x = torch.cat([x, next_byte], dim=1)

        # Stop cleanly at end of Bot turn
        decoded = generated.decode("ascii", errors="ignore")
        if "\n" in decoded or "User:" in decoded:
            decoded = decoded.split("\n")[0].replace("User:", "").strip()
            return decoded

    return generated.decode("ascii", errors="ignore").strip()

def run_demo():
    # Find the saved fine-tuned checkpoint
    candidate_ckpts = [
        os.path.join("runs", "gold_chat_demo_best.pt"),
        os.path.join("runs", "gold_chat_demo.pt"),
        os.path.join("runs", "gold_chat_demo_last.pt"),
    ]
    ckpt_path = next((p for p in candidate_ckpts if os.path.exists(p)), None)
    if not ckpt_path:
        print(f"[!] Could not find fine-tuned checkpoint in {candidate_ckpts}. Check your runs/ folder.")
        return

    print(f"\n[Chat] Loading fine-tuned model from {ckpt_path}...")
    # Import your model builder directly from hard_residual_lm.py
    import hard_residual_lm as hrlm
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    
    # Adjust constructor call below if hard_residual_lm uses a specific loader function
    if hasattr(hrlm, "load_model"):
        model = hrlm.load_model(ckpt_path, hard_file=HARD_FILE, device=DEVICE)
    else:
        raise RuntimeError(
            "Please map `model = ...` in run_demo() to your model instantiation function in hard_residual_lm.py"
        )

    test_questions = [
        "What is the capital of France?",
        "Who developed the theory of relativity?",
        "What is photosynthesis?",
        "When did World War II end?"
    ]

    print("\n================ SAMPLE DEMO OUTPUTS ================")
    for q in test_questions:
        prompt = f"User: {q}\nBot: "
        reply = generate_reply(model, prompt)
        print(f"User: {q}\nBot:  {reply}\n")
    print("=====================================================")

    print("\n[Interactive Mode] Type a question and press Enter (or 'quit' to exit):")
    while True:
        user_in = input("User: ").strip()
        if user_in.lower() in {"quit", "exit"}:
            break
        prompt = f"User: {user_in}\nBot: "
        reply = generate_reply(model, prompt)
        print(f"Bot:  {reply}\n")

if __name__ == "__main__":
    prepare_data()
    finetune_model()
    run_demo()
