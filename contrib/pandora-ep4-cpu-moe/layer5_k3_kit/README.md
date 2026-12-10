# Ergo Layer 5 - 3-bit up_proj replacement shard (K=3)

Replacement `model-experts-05.safetensors` for the Mia-AiLab Ergo 1.1T EXL3 checkpoint
(`Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks`, revision `0e4091a2`), plus an installer for the
airgapped Pandora server (Rocky Linux 9.6).

## Why

Expert L05/E206 is an outlier at Mia's 2-bit `up_proj` (relative error vs the official BF16
weights 0.8155, max|svh| 130.75). Bit widths are per layer in every loader we have (the GPU
Elastic VMM slot size and the CPU sidecar arena), so one expert cannot be 3-bit while the rest of
the layer is 2-bit. The fix is therefore to re-quantize the **up_proj of all 256 experts of
Layer 5** from the official BF16 weights (`Amazon-FMR/Ergo-bf16`).

Why 3-bit and not the earlier 4-bit patch: 3-bit is already used everywhere in this checkpoint
(every `down_proj` is 3-bit), so every loader and kernel path is known to handle it; 4-bit
`up_proj` is accepted by the loaders but is not exercised by anything in Mia's checkpoint.
3-bit also costs 4 MiB less per expert slot than 4-bit.

What changed in the file: only `model.layers.5.mlp.experts.{0..255}.up_proj.{trellis,svh}`.
`up_proj.trellis` is now I16 `[512, 256, 48]` (was `[512, 256, 32]`). `up_proj.suh` is
bit-identical to Mia's shared per-layer value (loaders require it to be identical across all
256 experts), `up_proj.mcg` is the unchanged sentinel, and all `down_proj` tensors are byte-for-byte
Mia's originals.

## Quality (relative L2 error of decoded `up_proj` vs official BF16, per expert)

| Layer 5 up_proj            | mean   | max    | E206   | slot size (w13) |
|----------------------------|--------|--------|--------|-----------------|
| Mia 2-bit (original)       | n/m *  | n/m *  | 0.8155 | 8 MiB           |
| **This kit, 3-bit**        | 0.1343 | 0.1375 (E109) | 0.1316 | 12 MiB   |
| Gemini 4-bit patch         | 0.0691 | 0.0728 | 0.0692 | 16 MiB          |
| Amazon MXFP4 (official)    | ~0.116 (measured 0.1159-0.1248 on E0/37/206/255) | | 0.1248 | - |

\* The original Mia 2-bit shard was not measured here (not available offline); a typical 2-bit
EXL3 expert sits near the 2-bit rate-distortion floor (~0.25), and E206 is the known 0.8155 outlier.

The 3-bit result is uniform: min 0.1316, max 0.1375, std 0.0010 across all 256 experts; E206 is
no longer an outlier. 3-bit is slightly *worse* than the official MXFP4 on average (0.134 vs
0.116) but removes the outlier; the 4-bit patch beats MXFP4.

## Size and checksums

| file                                     | bytes          | sha256 |
|------------------------------------------|----------------|--------|
| this kit `model-experts-05.safetensors`  | 6,455,275,448  | `09d50c36be5edf2dc3face27d0b0ec22bbaa881aa096b16e9e9498802e61114b` |
| Mia 2-bit original (HF LFS oid)          | 5,381,521,048  | `3b75ee43ced57c28fd68d054ed357e9b3d0e2685bf1287b7542b9b3c22a23f2c` |
| Gemini 4-bit patch                       | 7,529,017,368  | `3954d74bdd68c979fa6d372d76e9e9bc4b1fd181415864cf3beb467dcb1cbb55` |

The 3-bit shard is +1.0 GiB versus Mia's original (+4 MiB per expert) and 1.0 GiB smaller than
the 4-bit patch.

## Provenance

* BF16 source: `Amazon-FMR/Ergo-bf16` at commit `173c7520f36aca27fd694aeb5835c42b1a182827`,
  tensor `layers.5.feed_forward.up_proj` `[256, 8192, 4096]` BF16 (`model-00007-of-00065.safetensors`).
* Quantizer: `requant_ergo_layer5_exl3_k3.py` (ExLlamaV3 v1.2.0 `mcg` 0xCBAC1FED tail-biting
  Viterbi, K=3, run via CuPy on an RTX 4090), `quant_report.json` has per-expert numbers,
  `requant_k3_console.log` the console log. svh signs and the shared suh come from the 4-bit patch
  (which carries Mia's values).

## Install (on Pandora)

Run on a **local copy** of the Mia model directory, not a shared original. Needs only bash and
coreutils (plus `find`).

```
./install_layer5_k3.sh --dry-run /path/to/Ergo-1.1T-EXL3      # verify + report, change nothing
./install_layer5_k3.sh           /path/to/Ergo-1.1T-EXL3      # install
./install_layer5_k3.sh --rollback /path/to/Ergo-1.1T-EXL3     # restore the previous shard
```

The installer: verifies the payload against `SHA256SUMS` before touching anything; checks the
target has `model-experts-05.safetensors` and `model-experts-01.safetensors`; identifies the
installed shard by sha256 (Mia 2-bit / Gemini 4-bit / this 3-bit / unknown) and prints which; exits 0
if the 3-bit shard is already installed; checks free space; copies the payload to a temp name in
the target and verifies the copy; then **moves** (never deletes) the old shard to
`<dir>/_superseded/model-experts-05.safetensors.<label>.<UTC timestamp>` and renames the new file into place.
If the target contains a checksum list (`SHA256SUMS` etc.) it is backed up into `_superseded/` and
only the `model-experts-05` line is replaced. `--rollback` restores the most recent file in
`_superseded/` (the installed shard goes into `_superseded/` in turn, so running it twice swaps back).

After installing, **re-export any compiled Flare `.core`** that was built from the old Layer 5.

No config change is needed: `config.json` records only the global `bits_per_projection`
(`up_proj: 2`, `down_proj: 3`), and both the CPU sidecar (`exl3_loader.hpp`) and the GPU loader
(`exlr8_loader.py`) derive bits per layer from the trellis shape (`16 * bits` last dim). They print
a per-layer override notice for Layer 5 (up=3 bpw, 12 MiB/slot) at start-up.
