"""CurveVel-B (third family, independent validation): download the official split from the OpenFWI mirror to the
runtime disk and to Drive, then train InversionNet exactly as for CurveFault-B and FlatVel-B (official code and
settings: l1, 120 epochs) and test the validation-selected checkpoint and the final-epoch model.
Runs in the background next to notebook 10 (same runtime). Logs and checkpoints go to Drive results/invnet."""
import os, shutil, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = "/content/drive/MyDrive/fwi_refine"; SRC = f"{ROOT}/data/openfwi"; INV = f"{ROOT}/results/invnet"; LOC = "/content/data"
OF = "/content/OpenFWI"
HF = "https://huggingface.co/datasets/samitizerxu/openfwi/resolve/main"
GH = "https://raw.githubusercontent.com/lanl/OpenFWI/main/split_files"
os.makedirs(LOC, exist_ok=True); os.makedirs(INV, exist_ok=True); os.makedirs(SRC, exist_ok=True)

tot, used, free = shutil.disk_usage(f"{ROOT}")
print(f"Drive: {free / 1e9:.0f} GB free of {tot / 1e9:.0f} GB", flush=True)
TO_DRIVE = free > 60e9                     # the data (about 42 GB) are kept in Drive if there is room
if not TO_DRIVE: print("NOT ENOUGH DRIVE SPACE: data kept on the runtime disk only", flush=True)

files = []
for sp in ("curvevel_b_val", "curvevel_b_train"):
    txt = urllib.request.urlopen(f"{GH}/{sp}.txt").read().decode()
    open(f"{SRC}/{sp}.txt", "w").write(txt)
    files += [q.split("FWIOpenData/")[1] for l in txt.split("\n") for q in l.split()]
print(len(files), "files", flush=True)


def get(f):
    n = f.replace("/", "__")
    if os.path.exists(f"{LOC}/{n}"): return
    if os.path.exists(f"{SRC}/{n}"): shutil.copyfile(f"{SRC}/{n}", f"{LOC}/{n}"); return
    for attempt in range(4):
        r = subprocess.run(["wget", "-q", "-O", f"{LOC}/{n}.part", f"{HF}/{f}"])
        if r.returncode == 0: break
        time.sleep(20)
    else:
        print("FAILED", f, flush=True); return
    os.rename(f"{LOC}/{n}.part", f"{LOC}/{n}")
    if TO_DRIVE: shutil.copyfile(f"{LOC}/{n}", f"{SRC}/{n}.part"); os.rename(f"{SRC}/{n}.part", f"{SRC}/{n}")


t = time.time()
with ThreadPoolExecutor(6) as ex: list(ex.map(get, files))
print(f"download done in {(time.time() - t) / 60:.0f} min", flush=True)

if not os.path.isdir(OF):
    subprocess.run(f"git clone -q https://github.com/lanl/OpenFWI.git {OF} && cd {OF} && git checkout -q 48754806b7b4c5877259c6b958a87f4513fcdc0b", shell=True, check=True)
p = f"{OF}/dataset.py"; s = open(p).read()
a = "data = np.load(data_path)[:, :, ::self.sample_ratio, :]\n        data = data.astype('float32')"
b = "data = np.load(data_path, mmap_mode='r')[:, :, ::self.sample_ratio, :]   # memory-mapped (patch)\n        data = data if data.dtype == np.float32 else data.astype('float32')"
if a in s: open(p, "w").write(s.replace(a, b)); print("patched dataset.py", flush=True)
subprocess.run(f"""sed -i "s/map_location='cpu')/map_location='cpu', weights_only=False)/" {OF}/test.py""", shell=True)

for sp in ("curvevel_b_train", "curvevel_b_val"):
    pr = [tuple(q.split("FWIOpenData/")[1].replace("/", "__") for q in l.split()) for l in open(f"{SRC}/{sp}.txt").read().split("\n") if l.strip()]
    open(f"{OF}/split_files/{sp}_local.txt", "w").write("".join(f"{LOC}/{d}\t{LOC}/{v}\n" for d, v in pr))

if not os.path.exists(f"{INV}/cvb_invnet_l1/model_120.pth"):
    t = time.time()
    with open(f"{INV}/cvb_train_log.txt", "a") as f:
        subprocess.run(f"cd {OF} && python train.py -ds curvevel-b -n cvb_invnet_l1 -m InversionNet -g2v 0 -t curvevel_b_train_local.txt "
                       f"-v curvevel_b_val_local.txt -j 8 -o {INV}", shell=True, stdout=f, stderr=subprocess.STDOUT)
    print(f"training done in {(time.time() - t) / 3600:.1f} h", flush=True)
for ck in ("checkpoint", "model_120"):
    with open(f"{INV}/cvb_test_log_{ck}.txt", "w") as f:
        subprocess.run(f"cd {OF} && python test.py -ds curvevel-b -n cvb_invnet_l1 -m InversionNet -v curvevel_b_val_local.txt -r {ck}.pth -o {INV} -j 8",
                       shell=True, stdout=f, stderr=subprocess.STDOUT)
print("CVB done", flush=True)
