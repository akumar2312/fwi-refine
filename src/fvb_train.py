"""FlatVel-B InversionNet replication, run in the background next to notebook 08 (same runtime):
copy the official split to the runtime disk, train exactly as in the OpenFWI README (l1, 120 epochs), then test the
validation-selected checkpoint and the final-epoch model. Logs and checkpoints go to Drive results/invnet."""
import os, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/content/drive/MyDrive/fwi_refine"; SRC = f"{ROOT}/data/openfwi"; INV = f"{ROOT}/results/invnet"; LOC = "/content/data"
OF = "/content/OpenFWI"
os.makedirs(LOC, exist_ok=True); os.makedirs(INV, exist_ok=True)
if not os.path.isdir(OF):
    subprocess.run(f"git clone -q https://github.com/lanl/OpenFWI.git {OF} && cd {OF} && git checkout -q 48754806b7b4c5877259c6b958a87f4513fcdc0b", shell=True, check=True)
p = f"{OF}/dataset.py"; s = open(p).read()
a = "data = np.load(data_path)[:, :, ::self.sample_ratio, :]\n        data = data.astype('float32')"
b = "data = np.load(data_path, mmap_mode='r')[:, :, ::self.sample_ratio, :]   # memory-mapped (patch)\n        data = data if data.dtype == np.float32 else data.astype('float32')"
if a in s: open(p, "w").write(s.replace(a, b)); print("patched dataset.py", flush=True)
subprocess.run(f"""sed -i "s/map_location='cpu')/map_location='cpu', weights_only=False)/" {OF}/test.py""", shell=True)


def pairs_of(split):
    out = []
    for l in open(f"{SRC}/{split}.txt").read().split("\n"):
        if l.strip(): out.append(tuple(q.split("FWIOpenData/")[1].replace("/", "__") for q in l.split()))
    return out


def cp(n):
    if not os.path.exists(f"{LOC}/{n}") or os.path.getsize(f"{LOC}/{n}") != os.path.getsize(f"{SRC}/{n}"): shutil.copyfile(f"{SRC}/{n}", f"{LOC}/{n}")


for sp in ("flatvel_b_train", "flatvel_b_val"):
    pr = pairs_of(sp)
    open(f"{OF}/split_files/{sp}_local.txt", "w").write("".join(f"{LOC}/{d}\t{LOC}/{v}\n" for d, v in pr))
    t = time.time()
    with ThreadPoolExecutor(8) as ex: list(ex.map(cp, [q for x in pr for q in x]))
    print(sp, len(pr), "pairs copied", f"{time.time() - t:.0f}s", flush=True)

if not os.path.exists(f"{INV}/fvb_invnet_l1/model_120.pth"):
    with open(f"{INV}/fvb_train_log.txt", "a") as f:
        subprocess.run(f"cd {OF} && python train.py -ds flatvel-b -n fvb_invnet_l1 -m InversionNet -g2v 0 -t flatvel_b_train_local.txt "
                       f"-v flatvel_b_val_local.txt -j 8 -o {INV}", shell=True, stdout=f, stderr=subprocess.STDOUT)
for ck in ("checkpoint", "model_120"):
    with open(f"{INV}/fvb_test_log_{ck}.txt", "w") as f:
        subprocess.run(f"cd {OF} && python test.py -ds flatvel-b -n fvb_invnet_l1 -m InversionNet -v flatvel_b_val_local.txt -r {ck}.pth -o {INV} -j 8",
                       shell=True, stdout=f, stderr=subprocess.STDOUT)
print("FVB done", flush=True)
