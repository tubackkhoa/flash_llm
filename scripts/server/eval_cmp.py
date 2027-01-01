"""Loss of several Flash checkpoints on the same held-out data: SFT replies (assistant tokens only),
the last 2M tokens of vi_mix (voice2's pretraining val) and the last 2M tokens of vi_chat2."""
import os, sys, torch
ROOT = os.path.expanduser("~/flash-bench/minimind"); sys.path[:0] = [ROOT, os.path.join(ROOT, "trainer")]
from model.model_flash import FlashConfig, MiniMindFlash
from train_flash import PretrainData, SFTData
sets = {"sft replies": SFTData(os.path.join(ROOT, "dataset/vi")),
        "vi_mix val": PretrainData(os.path.join(ROOT, "dataset/vi_mix/pretrain.bin"), 1024),
        "vi_chat2 val": PretrainData(os.path.join(ROOT, "dataset/vi_chat2/pretrain.bin"), 1024)}
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MiniMindFlash(FlashConfig(**ck["config"])); m.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=False)
    m.cuda().eval(); n = sum(p.numel() for p in m.parameters()) / 1e6
    res = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for name, d in sets.items():
            ls = [m(x.cuda(), labels=y.cuda())["ce"].float().item() for x, y in d.val_batches(8, 60)]
            res.append(f"{name} {sum(ls) / len(ls):.3f}")
    print(f"{os.path.basename(path)} ({n:.1f}M): " + " | ".join(res), flush=True)
