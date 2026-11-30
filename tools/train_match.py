"""
Trains the learned Match model:  sound features (X)  ->  synth settings (Y).

  python3 train_match.py <data_prefix[,data_prefix2,...]> [epochs] [out_prefix]

  data_prefix   what render_dataset wrote (<prefix>_X.f16, <prefix>_Y.f32, <prefix>_meta.json)
  writes        <out_prefix>.mzmodel   (the weights, a small binary the plugin can read)
                <out_prefix>_report.txt (how good it is, setting by setting)

The model is a small fully-connected network (a few million to about 20 million weights, depending on the layer sizes). Continuous settings are predicted
as 0..1 numbers, "choice" settings (wavetable, filter type...) as a probability for each option.
"""
import sys, json, struct, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

prefix = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 40
out = sys.argv[3] if len(sys.argv) > 3 else prefix + "_model"
HIDDEN = [2048, 1024, 512]
REAL_REPEAT = 8          # rows from REAL recordings (data pieces named real*) count this many times in training: there are far fewer of them

prefixes = prefix.split(",")                 # several data chunks can be given, separated by commas
meta = json.load(open(prefixes[0] + "_meta.json"))
F, G, genes = meta["featureSize"], meta["numGenes"], meta["genes"]
import os
# load every data piece into ONE preallocated array (no second copy: with hundreds of thousands of sounds memory matters)
present = [p for p in prefixes if os.path.exists(p + "_X.f16")]
counts = [os.path.getsize(p + "_X.f16") // (2 * F) for p in present]
N0 = sum(counts)
X = np.empty((N0, F), dtype=np.float16); Y = np.empty((N0, G), dtype=np.float32); isReal = np.zeros(N0, dtype=bool)
at = 0
for p, c in zip(present, counts):
    X[at:at + c] = np.fromfile(p + "_X.f16", dtype=np.float16).reshape(-1, F)
    Y[at:at + c] = np.fromfile(p + "_Y.f32", dtype=np.float32).reshape(-1, G)
    isReal[at:at + c] = os.path.basename(p).startswith("real")
    at += c
print(int(isReal.sum()), "rows are from real recordings")
N = len(X)
print(f"{N} samples, {F} inputs, {G} settings")

# output layout: continuous gene -> 1 number; choice gene -> n logits
slices, o = [], 0
for g in genes:
    w = g["n"] if g["choice"] else 1
    slices.append((o, o + w)); o += w
OUT = o

rng = np.random.default_rng(1)
perm = rng.permutation(N)
nval = max(500, N // 20)
va, tr = perm[:nval], perm[nval:]
if isReal.any():                       # real recordings: keep a share for checking, and count the rest several times
    rv = perm[isReal[perm]][: max(30, int(isReal.sum()) // 8)]
    va = np.unique(np.concatenate([va, rv])); vs = set(va.tolist()); tr = np.array([i for i in perm if i not in vs])
    realTr = tr[isReal[tr]]
    tr = np.concatenate([tr] + [realTr] * (REAL_REPEAT - 1))
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("training on", dev)
Xt = torch.from_numpy(X)            # stays float16 in memory, converted per batch
Yt = torch.from_numpy(Y)
# mean / standard deviation of every input, in chunks (a full float32 copy would not fit in memory for a big data set)
_u = np.unique(tr); _s = torch.zeros(F, dtype=torch.float64); _q = torch.zeros(F, dtype=torch.float64)
for i in range(0, len(_u), 20000):
    c = Xt[_u[i:i + 20000]].double(); _s += c.sum(0); _q += (c * c).sum(0)
mean = (_s / len(_u)).float(); std = ((_q / len(_u) - mean.double() ** 2).clamp_min(0).sqrt() + 1e-3).float()
mean, std = mean.to(dev), std.to(dev)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        dims = [F] + HIDDEN
        s.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(HIDDEN))])
        s.head = nn.Linear(dims[-1], OUT)
        s.drop = nn.Dropout(0.15)
    def forward(s, x):
        x = (x - mean) / std
        for l in s.layers: x = s.drop(Fn.relu(l(x)))
        return s.head(x)

net = Net().to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
steps = epochs * ((len(tr) + 255) // 256)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)

def loss_fn(pred, y):
    total = 0.0
    for (a, b), g, k in zip(slices, genes, range(G)):
        if g["choice"]:
            tgt = torch.round(y[:, k] * (g["n"] - 1)).long()
            total = total + Fn.cross_entropy(pred[:, a:b], tgt) * 0.25
        else:
            total = total + Fn.mse_loss(torch.sigmoid(pred[:, a]), y[:, k]) * 4.0
    return total / G

def evaluate(idx):
    net.eval(); errs, accs = [[] for _ in range(G)], [[] for _ in range(G)]
    with torch.no_grad():
        for i in range(0, len(idx), 1024):
            b = idx[i:i + 1024]; x = Xt[b].float().to(dev); y = Yt[b].to(dev)
            p = net(x)
            for k, ((a, bb), g) in enumerate(zip(slices, genes)):
                if g["choice"]:
                    tgt = torch.round(y[:, k] * (g["n"] - 1)).long()
                    accs[k].append((p[:, a:bb].argmax(1) == tgt).float().cpu())
                else:
                    errs[k].append((torch.sigmoid(p[:, a]) - y[:, k]).abs().cpu())
    net.train()
    return [torch.cat(e).mean().item() if e else None for e in errs], [torch.cat(a).mean().item() if a else None for a in accs]

t0 = time.time()
for ep in range(epochs):
    order = tr[rng.permutation(len(tr))]; run = 0.0; nb = 0
    for i in range(0, len(order), 256):
        b = order[i:i + 256]
        x = Xt[b].float().to(dev); y = Yt[b].to(dev)
        loss = loss_fn(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run += loss.item(); nb += 1
    if ep % 3 == 2 or ep == epochs - 1:
        errs, accs = evaluate(va)
        cont = [e for e in errs if e is not None]; ch = [a for a in accs if a is not None]
        print(f"epoch {ep+1:3d}  train loss {run/nb:.4f}   val: mean abs error {np.mean(cont):.3f} (0..1 scale)   choice accuracy {np.mean(ch):.2%}   {time.time()-t0:.0f}s")
    else:
        print(f"epoch {ep+1:3d}  train loss {run/nb:.4f}")

# ---- report: how good, setting by setting, compared with "always guess the average" ----
errs, accs = evaluate(va)
base = np.abs(Y[va] - Y[tr].mean(0)).mean(0)
rep = ["setting            model error   guess-average error   (choices: accuracy vs most common option)"]
for k, g in enumerate(genes):
    if g["choice"]:
        cls = np.round(Y[:, k] * (g["n"] - 1)).astype(int); common = np.bincount(cls[tr], minlength=g["n"]).max() / len(tr)
        rep.append(f"{g['name']:<16} accuracy {accs[k]:.1%}   (most common option: {common:.1%})")
    else:
        rep.append(f"{g['name']:<16} {errs[k]:.3f}         {base[k]:.3f}")
open(out + "_report.txt", "w").write("\n".join(rep))
print("\n".join(rep))

# ---- export: MZM1 | numLayers | for each: rows, cols, float16 weights (rows x cols), float32 bias | input mean/std (float32) | gene slices ----
net.eval()
with open(out + ".mzmodel", "wb") as f:
    f.write(b"MZM1")
    layers = list(net.layers) + [net.head]
    f.write(struct.pack("<iiii", len(layers), F, OUT, G))
    f.write(mean.cpu().numpy().astype("<f4").tobytes()); f.write(std.cpu().numpy().astype("<f4").tobytes())
    for l in layers:
        w = l.weight.detach().cpu().numpy().astype("<f2"); bvec = l.bias.detach().cpu().numpy().astype("<f4")
        f.write(struct.pack("<ii", w.shape[0], w.shape[1])); f.write(w.tobytes()); f.write(bvec.tobytes())
    for (a, b), g in zip(slices, genes):
        f.write(struct.pack("<iii", a, b, 1 if g["choice"] else 0))
import os
print("saved", out + ".mzmodel", os.path.getsize(out + ".mzmodel") // 1024, "KB")
