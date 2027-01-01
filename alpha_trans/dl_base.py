"""Download public EN<->VI baselines and convert them to CTranslate2 int8 (CPU)."""
import os, subprocess, sys
from huggingface_hub import snapshot_download
B = os.path.expanduser("~/mt/base")
for repo in sys.argv[1:]:
    name = repo.split("/")[-1]; hf = f"{B}/hf/{name}"; ct = f"{B}/ct2/{name}"
    snapshot_download(repo, local_dir=hf, allow_patterns=["*.json", "*.spm", "*.model", "*.txt", "pytorch_model.bin", "model.safetensors"])
    print(name, sorted(os.listdir(hf)), flush=True)
    if not os.path.exists(ct + "/model.bin"):
        r = subprocess.run([os.path.dirname(sys.executable) + "/ct2-transformers-converter", "--model", hf, "--output_dir", ct, "--quantization", "int8", "--force"], capture_output=True, text=True)
        print(name, "convert rc", r.returncode, (r.stdout + r.stderr)[-600:], flush=True)
print("DL_DONE")
