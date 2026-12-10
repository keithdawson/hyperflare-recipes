# Pandora EP4 + CPU expert sidecar (`ergo-cpu-moe`)

This is the host-side half of the Pandora build: 4× RTX PRO 6000 (SM120) running Ergo as Mia EXL3 with EP4, plus
2× EPYC 9655. The GPU-side changes are on the `pandora-ep4-cpu-moe` branches of this repo, `flashinfer` and
`hyperflare-inference`.

| Folder | Contents |
|---|---|
| `cpu_moe/` | `ergo-cpu-moe`: a dual-socket CPU daemon that computes cold experts, in MXFP4 or the GPUs' own Mia EXL3 (`--format exl3`). It includes the mailbox ABI (`ergo_cpu_moe_abi.h`), the AVX-512 kernels, unit tests and `exl3_variants_bench.cpp`. Build and test with `build_and_test.sh`. |
| `deploy/` | Pandora deploy guide (`README_DEPLOY_PANDORA.md`), `load_and_run.sh` and the compose file. |
| `layer5_k3_kit/` | The 3-bit re-quantization of Ergo Layer 5 `up_proj`, which fixes the L05/E206 outlier. It holds the installer, quantizer, report and checksums. The 6.0 GiB shard itself is not in git; its sha256 is in `SHA256SUMS`. |
| `tools/` | Pin-file and sensitivity-table builders, the Layer 5 K=4 requantizer, and `exl3ref/fetch_and_check.py`, an independent numpy EXL3 reference. That script also regenerates the test fixtures, which are not in git. |
| `data/` | Generated pin and sensitivity tables used by the pin and overflow options. |

Not in git: built binaries, weight shards, test fixtures (derived from model weights), offline wheels and
container images.
