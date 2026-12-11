"""scripts/glint_teacher_margins.py MODEL_DIR ARTIFACTS ROLL_OFFSET FORCE_FILE OUT_LOG
Teacher (HF BF16, sdpa) margins at the forced rollout positions, for the landing gate against the original model.
Rebuilds the lean decoder's rollout prompts exactly: prompt k = eval tokens [k*128+off, k*128+off+64), then the 31 forced
tokens FORCE[k*32 .. k*32+30]; the 32 scored positions are 63..94. Writes MOJO_ROLL (teacher argmax) and MOJO_MARGIN
(bf16 top1 - top2 logit gap x100, truncated) lines in the decoder's log format, so glint_attr_score.py can use the teacher
as REF. Verification tooling only; nothing here is on a forward or eval path."""
import sys
import torch
import transformers
from transformers import AutoModelForCausalLM

MODEL_DIR, ART, OFF, FORCE, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
toks = list(map(int, open(f"{ART}/eval_tokens_2048.txt").read().split()))
frc = list(map(int, open(FORCE).read().split()))
assert len(toks) == 2048 and len(frc) == 384, (len(toks), len(frc))
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda").eval()
rolls, margs = [], []
with torch.no_grad():
    for k in range(12):
        seq = toks[k * 128 + OFF: k * 128 + OFF + 64] + frc[k * 32: k * 32 + 31]
        assert len(seq) == 95
        lg = model(torch.tensor([seq], device="cuda")).logits[0, 63:95]
        assert lg.dtype == torch.bfloat16
        top = torch.topk(lg.float(), 2, dim=-1)
        rolls.append(top.indices[:, 0].tolist())
        margs.append([int((a - b) * 100.0) for a, b in top.values.tolist()])
with open(OUT, "w") as f:
    f.write(f"TEACHER hf_bf16_sdpa transformers {transformers.__version__} torch {torch.__version__} "
            f"roll_offset {OFF} force {FORCE}\n")
    for k in range(12):
        f.write(f"MOJO_MARGIN prompt {k} m100 " + " ".join(map(str, margs[k])) + "\n")
    for k in range(12):
        f.write(f"MOJO_ROLL prompt {k} tokens " + " ".join(map(str, rolls[k])) + "\n")
print("wrote", OUT)
