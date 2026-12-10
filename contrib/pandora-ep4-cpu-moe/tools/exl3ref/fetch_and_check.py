"""Independent numpy reference for Mia EXL3 (mcg) expert decode, cross-checked against Amazon MXFP4.

Fetches one expert's tensors (HTTP range requests, or the local patched layer-5 shard), decodes the
trellis tiles exactly as exllamav3 `dq` does, rebuilds the effective weight matrix
    W_eff = diag(suh) . H . W~ . H . diag(svh)        (y = x @ W_eff, H = blockdiag(H128 / sqrt(128)))
and reports cosine similarity against Amazon's MXFP4 weights for the same expert. Also writes a
fixture (.bin files) for the C++ sidecar test: raw tiles, scale vectors, a test input, and the
reference expert output.
"""
import hashlib, json, os, struct, sys, urllib.request
import numpy as np

DATA = sys.argv[1]                      # untrusted-data directory (downloads + fixtures)
LAYER = int(sys.argv[2])
EXPERT = int(sys.argv[3])
LOCAL_MIA = sys.argv[4] if len(sys.argv) > 4 else ""   # optional local Mia shard for this layer
os.makedirs(DATA, exist_ok=True)

MIA = "https://huggingface.co/Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks/resolve/0e4091a28801dc0104575e5977dc5f2c6e43b809"
AMZ = "https://huggingface.co/Amazon-FMR/Ergo/resolve/6c3135eb42c8ef2ae46eb693e1a503f57432ff26"
H, I = 8192, 4096


def http_range(url, a, b):
    req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b - 1}", "User-Agent": "exl3-ref-check"})
    with urllib.request.urlopen(req) as r:
        data = r.read()
    assert len(data) == b - a, (url, a, b, len(data))
    return data


class Shard:
    def __init__(self, src):
        self.src = src
        self.local = not src.startswith("http")
        n = struct.unpack("<Q", self.read(0, 8))[0]
        self.hdr = json.loads(self.read(8, 8 + n))
        self.base = 8 + n

    def read(self, a, b):
        if self.local:
            with open(self.src, "rb") as f:
                f.seek(a)
                return f.read(b - a)
        return http_range(self.src, a, b)

    def tensor(self, name, sub=None):
        m = self.hdr[name]
        dt = {"I16": np.int16, "F16": np.float16, "U8": np.uint8, "I32": np.int32, "BF16": np.uint16, "F32": np.float32}[m["dtype"]]
        o0, o1 = m["data_offsets"]
        shape = m["shape"]
        if sub is not None:                       # slice along dim 0: sub = index
            row = int(np.prod(shape[1:])) * np.dtype(dt).itemsize
            o0, o1, shape = o0 + sub * row, o0 + (sub + 1) * row, shape[1:]
        key = hashlib.sha1(f"{self.src}|{name}|{sub}".encode()).hexdigest()[:16]
        cache = os.path.join(DATA, f"{key}.raw")
        if os.path.exists(cache) and os.path.getsize(cache) == o1 - o0:
            raw = open(cache, "rb").read()
        else:
            raw = self.read(self.base + o0, self.base + o1)
            open(cache, "wb").write(raw)
        return np.frombuffer(raw, dtype=dt).reshape(shape), m


# ---------------- EXL3 mcg decode (exllamav3 quant/exl3_dq.cuh `dq` + codebook.cuh decode_3inst<1>) ----------------
def mcg_value(idx):
    x = (idx.astype(np.uint64) * 0xCBAC1FED) & 0xFFFFFFFF
    x = ((x & 0x8FFF8FFF) ^ 0x3B603B60).astype(np.uint32)
    lo = (x & 0xFFFF).astype(np.uint16).view(np.float16)
    hi = (x >> 16).astype(np.uint16).view(np.float16)
    return (lo + hi).astype(np.float16)          # fp16 add, round-to-nearest


def tile_positions():
    """state t = lane*8 + j -> (k row, n col) in the 16x16 tile (exllamav3 reconstruct_tile)."""
    k = np.empty(256, np.int64)
    n = np.empty(256, np.int64)
    for lane in range(32):
        for j in range(8):
            k[lane * 8 + j] = 2 * (lane & 3) + (0, 1, 8, 9)[j & 3]
            n[lane * 8 + j] = 2 * ((lane >> 3) + (4 if j >= 4 else 0)) + ((lane >> 2) & 1)
    return k, n


def decode_trellis(tr):
    """tr: [K16, N16, 16*bits] int16 -> W~ [K, N] float32 (y = x @ W~)."""
    k16, n16, words = tr.shape
    bits = words // 16
    u16 = tr.reshape(-1, words).view(np.uint16).astype(np.uint32)
    u32 = (u16[:, 1::2] << 16) | u16[:, 0::2]           # little-endian uint32 view of the tile
    nbits = 256 * bits
    t = np.arange(256)
    b0 = (t * bits + bits - 16 + nbits) % nbits         # window start bit (cyclic)
    # gather 16 window bits MSB-first: bit b lives in word b>>5 at position 31-(b&31)
    idx = np.zeros((u32.shape[0], 256), np.uint32)
    for i in range(16):
        b = (b0 + i) % nbits
        bit = (u32[:, b >> 5] >> (31 - (b & 31))) & 1
        idx = (idx << 1) | bit
    vals = mcg_value(idx).astype(np.float32)            # [tiles, 256]
    kk, nn = tile_positions()
    tiles = np.zeros((u32.shape[0], 16, 16), np.float32)
    tiles[:, kk, nn] = vals
    return tiles.reshape(k16, n16, 16, 16).transpose(0, 2, 1, 3).reshape(k16 * 16, n16 * 16)


def h128():
    h = np.ones((1, 1))
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(128.0)).astype(np.float64)


H128 = h128()


def blk_h(v):  # apply blockdiag(H128) along last axis
    s = v.shape
    return (v.reshape(*s[:-1], s[-1] // 128, 128) @ H128).reshape(s)


def mxfp4_dequant(q, s):
    """Amazon MXFP4 [rows, cols/2] nibbles + [rows, cols/32] UE8M0 -> [rows, cols] (y = W @ x)."""
    e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    lo, hi = e2m1[q & 15], e2m1[q >> 4]
    w = np.stack([lo, hi], -1).reshape(q.shape[0], -1)
    sc = np.where(s == 255, np.nan, np.ldexp(1.0, s.astype(np.int32) - 127)).astype(np.float32)
    return w * np.repeat(sc, 32, axis=1)


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


mia = Shard(LOCAL_MIA or f"{MIA}/model-experts-{LAYER:02d}.safetensors")
pfx = f"model.layers.{LAYER}.mlp.experts.{EXPERT}"
T = {}
for p in ("up_proj", "down_proj"):
    for s in ("trellis", "suh", "svh", "mcg"):
        T[p, s], meta = mia.tensor(f"{pfx}.{p}.{s}")
    print(f"mia {p}: trellis {T[p, 'trellis'].shape} {mia.hdr[f'{pfx}.{p}.trellis']['dtype']}, "
          f"mcg=0x{int(T[p, 'mcg'].ravel()[0]) & 0xffffffff:08x}, suh {T[p, 'suh'].shape}, svh {T[p, 'svh'].shape}")

Wt_up = decode_trellis(T["up_proj", "trellis"])          # [8192, 4096]
Wt_dn = decode_trellis(T["down_proj", "trellis"])        # [4096, 8192]
f = lambda a: a.astype(np.float64)


def eff(Wt, suh, svh):
    """W_eff = diag(suh) H W~ H diag(svh), so y = x @ W_eff."""
    A = blk_h(f(Wt).T).T          # H along rows (k): (H W~) since H symmetric
    A = blk_h(A)                  # H along cols (n): (H W~) H
    return f(suh)[:, None] * A * f(svh)[None, :]
Weff_up = eff(Wt_up, T["up_proj", "suh"], T["up_proj", "svh"])     # [8192 in, 4096 out]
Weff_dn = eff(Wt_dn, T["down_proj", "suh"], T["down_proj", "svh"]) # [4096 in, 8192 out]

amz_idx = json.loads(urllib.request.urlopen(urllib.request.Request(f"{AMZ}/model.safetensors.index.json", headers={"User-Agent": "exl3-ref-check"})).read())
amz = Shard(f"{AMZ}/{amz_idx['weight_map'][f'layers.{LAYER}.feed_forward.up_proj']}")
lp = f"layers.{LAYER}.feed_forward."
uq, _ = amz.tensor(lp + "up_proj", EXPERT); us, _ = amz.tensor(lp + "up_proj_scale", EXPERT)
dq, _ = amz.tensor(lp + "down_proj", EXPERT); ds, _ = amz.tensor(lp + "down_proj_scale", EXPERT)
A_up = mxfp4_dequant(uq, us)            # [4096 out, 8192 in]
A_dn = mxfp4_dequant(dq, ds)            # [8192 out, 4096 in]
print(f"cos(Mia up, Amazon up)   = {cos(Weff_up.T, A_up):.4f}   rel-norm {np.linalg.norm(Weff_up)/np.linalg.norm(A_up):.4f}")
print(f"cos(Mia down, Amazon dn) = {cos(Weff_dn.T, A_dn):.4f}   rel-norm {np.linalg.norm(Weff_dn)/np.linalg.norm(A_dn):.4f}")
# negative control: wrong in-tile order must destroy the match
bad = decode_trellis(T["up_proj", "trellis"]).reshape(512, 16, 256, 16).transpose(0, 3, 2, 1).reshape(8192, 4096)
print(f"control (transposed tiles) cos = {cos(eff(bad, T['up_proj','suh'], T['up_proj','svh']).T, A_up):.4f}")

# ---------------- reference expert forward (fp64) + fixture for the C++ test ----------------
rng = np.random.default_rng(1234 + LAYER * 1000 + EXPERT)
M = 3
x = (rng.standard_normal((M, H)) * 0.5).astype(np.float32)
x_bf16 = (x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16
xb = (x_bf16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
h = xb @ Weff_up
a = np.where(h > 0, h * h, 0.0)
a = ((a.astype(np.float32).view(np.uint32) + 0x7FFF + ((a.astype(np.float32).view(np.uint32) >> 16) & 1)) >> 16 << 16).view(np.float32).astype(np.float64)
y_mia = a @ Weff_dn
h_a = xb @ A_up.T.astype(np.float64)
a_a = np.where(h_a > 0, h_a * h_a, 0.0)
y_amz = a_a @ A_dn.T.astype(np.float64)
print(f"expert output cos(Mia ref, Amazon MXFP4 ref) = {np.mean([cos(y_mia[m], y_amz[m]) for m in range(M)]):.4f}")

fx = os.path.join(DATA, f"fixture_L{LAYER}_E{EXPERT}")
os.makedirs(fx, exist_ok=True)
for p in ("up_proj", "down_proj"):
    T[p, "trellis"].tofile(os.path.join(fx, f"{p}.trellis.i16"))
    T[p, "suh"].astype(np.float16).tofile(os.path.join(fx, f"{p}.suh.f16"))
    T[p, "svh"].astype(np.float16).tofile(os.path.join(fx, f"{p}.svh.f16"))
x_bf16.astype(np.uint16).tofile(os.path.join(fx, "x.bf16"))
y_mia.astype(np.float32).tofile(os.path.join(fx, "y_ref.f32"))
json.dump({"layer": LAYER, "expert": EXPERT, "M": M,
           "bits_up": int(T["up_proj", "trellis"].shape[2] // 16), "bits_dn": int(T["down_proj", "trellis"].shape[2] // 16)},
          open(os.path.join(fx, "meta.json"), "w"))
print("fixture:", fx)
