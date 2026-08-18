<div align="center">

# CUDA Hook Crypto

**Transparent, fail-closed protection for CUDA code and CPU–GPU data crossing PCIe**

[![CUDA 13](https://img.shields.io/badge/CUDA-13.0-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
![GPU](https://img.shields.io/badge/GPU-sm__89-355C8A)
![API](https://img.shields.io/badge/API-CUDA%20Driver-59A89C)
![Status](https://img.shields.io/badge/status-research%20prototype-E98562)

[Overview](#overview) · [Performance](#performance) · [Quick start](#quick-start) · [Coverage](#coverage) · [Documentation](#documentation)

</div>

> [!WARNING]
> This branch is a research prototype, not a production security boundary. Read
> [Known limitations](#known-limitations) before using it with real workloads.

## Overview

CUDA Hook Crypto is an `LD_PRELOAD` library that interposes CUDA Driver APIs without
requiring application recompilation. It protects selected code and host↔device data
paths with AES-GCM-128, records UVA provenance, and rejects unsupported protected
paths instead of silently falling back to plaintext.

The current CUDA 13 path is the **noreg** build: embedded cubins are launched through
the Driver API, avoiding the frozen nvcc host-stub/fatbin registration conflict with
applications sharing `libcudart.so.13`.

### What it protects

- **Explicit copies:** HtoD/DtoH `cuMemcpy*` traffic, including async, generic,
  `_ptds`/`_ptsz`, and validated 2D/3D paths.
- **CUDA Graph copies:** supported root HtoD and leaf DtoH memcpy nodes are protected
  on every replay with a fresh nonce.
- **Mapped pinned UVA:** direct kernel access can be redirected through encrypted
  backing and temporary device plaintext, with authenticated write-back.
- **CUDA modules:** cubin/fatbin load, integrity binding, encryption, and launch-time
  recovery.
- **Provenance:** allocation, mapping, kernel argument, offset, creator/launch
  backtrace, and backing location are correlated where available.

```mermaid
flowchart LR
    A[CUDA application] --> B[LD_PRELOAD interposition]
    B --> C[Copy / Graph hooks]
    B --> D[UVA launch scanner]
    B --> E[Cubin load and launch hooks]

    C --> F[CPU AES-GCM]
    F -->|ciphertext over PCIe| G[GPU verify + decrypt]
    G --> H[Application kernels]
    H --> I[GPU AES-GCM]
    I -->|ciphertext over PCIe| J[CPU verify + commit]

    D --> K[allocation + mapping registry]
    K --> L[mapped shadow / Graph plan]
    E --> M[CUKEX-bound code integrity]
```

## Performance

The figure below is generated from the tracked benchmark CSV. It compares:

1. **No Hook** — the library is not loaded.
2. **Hook / Protection Off** — interposition is active, but the corresponding
   cryptographic protection is disabled.
3. **Hook / AES-GCM On** — the protected path is fully active.

![Payload-size throughput and protected-stage composition](docs/assets/payload-size-stage-breakdown.svg)

### Headline results

RTX 4080 SUPER 16 GiB, Driver 595.84, 64 MiB payload, median of three rounds:

| Path | No Hook | Hook / Off | Hook / AES-GCM | Protected slowdown |
| --- | ---: | ---: | ---: | ---: |
| `cuMemcpyHtoD`* | 22.331 GiB/s | 22.334 GiB/s | 4.808 GiB/s | 4.64× |
| `cuMemcpyDtoH` | 24.475 GiB/s | 24.473 GiB/s | 3.230 GiB/s | 7.58× |
| HtoD async, batch 4 | 22.348 GiB/s | 22.349 GiB/s | 4.719 GiB/s | 4.74× |
| Graph memcpy HtoD | 22.346 GiB/s | 22.349 GiB/s | 3.732 GiB/s | 5.99× |
| Graph memcpy DtoH | 24.498 GiB/s | 24.494 GiB/s | 2.556 GiB/s | 9.58× |
| Graph direct mapped-UVA RW | 16.049 GiB/s | 16.077 GiB/s | 1.598 GiB/s | 10.04× |
| Direct-launch mapped-UVA RW | 16.063 GiB/s | 16.042 GiB/s | 1.356 GiB/s | 11.85× |

\* The optimized 64 MiB HtoD result uses the experimental two-slot chunk pipeline
(`HOOK_HTOD_PIPELINE=1`). It remains opt-in until AEAD metadata AAD binds copy identity,
chunk offset/length, and destination. The DtoH optimization is enabled by default and
defers private staging scrub until pool eviction or context teardown.

Key observations:

- Payload size materially changes effective throughput. HtoD protection rises from
  0.030 GiB/s at 4 KiB to 4.808 GiB/s at 64 MiB as fixed launch/authentication costs
  are amortized; native HtoD plateaus near 22.3 GiB/s from 16 MiB onward.
- The bottleneck also changes with size. At 4 KiB, GPU authentication/decryption is
  79% of profiled HtoD stage time; at 64 MiB, CPU AES-GCM is 48%, GPU authentication/
  decryption 34%, and PCIe ciphertext transfer 17%.
- DtoH changes even more: GPU AES-GCM is 94% of the 4 KiB profile, while at 64 MiB
  host commit is 34%, CPU authentication/decryption 29%, GPU AES-GCM 25%, and PCIe
  12%.
- Loading the Hook with protection disabled changes large-copy throughput by less
  than 0.1%; the dominant protected cost is the authenticated-encryption pipeline,
  not symbol dispatch.
- Protected HtoD batch-4 reaches 4.719 GiB/s, about 24.5% above protected serial
  HtoD, showing useful overlap potential.
- Contiguous 2D/3D layouts are coalesced into one AEAD transaction; pitched layouts
  retain a protected per-row fallback.
- All valid benchmark cases passed correctness verification; cryptographic failure
  counters and `plaintext_fallback` remained zero.

Full methodology, size scaling, stage timing, completion latency, and all results:

- [Benchmark report](api-throughput-20260819.md)
- [Machine-readable summary](results/api-throughput-20260819-summary.csv)
- [Instrumented stage timing](results/api-stage-timing-20260819.csv)
- [Reproducible plot script](tools/plot_api_throughput.py)

The broader 64 MiB comparison across 23 copy, Graph, 2D/3D, and mapped-UVA paths is
kept as a secondary figure: [full API comparison](docs/assets/api-throughput-64mib.svg).

Regenerate the figure:

```bash
python3 tools/plot_api_throughput.py \
  --csv results/api-throughput-20260819-summary.csv \
  --stage-csv results/api-stage-timing-20260819.csv \
  --output-dir docs/assets
```

The lower panels use a separate instrumented protected run with 51–52 samples per
payload size. Percentages are normalized within the measured stage sum; they are not
estimated from throughput and are not substituted for the end-to-end latency above.

> [!NOTE]
> Benchmark runs used `CUKEX_GRID_SIZE=1 CUKEX_BLOCK_SIZE=1` to exclude the long
> diagnostic initialization from timed samples. That setting is for regression and
> performance isolation; it is not equivalent to the production `auto` integrity
> configuration.

## Quick start

### Requirements

- Linux with `LD_PRELOAD` support
- NVIDIA Driver with CUDA Driver API support
- CUDA Toolkit 13.0 for the current noreg build
- OpenSSL development headers, GMP, and the build dependencies checked by `make`
- An NVIDIA GPU matching the selected `GPU_ARCH` (current tested target: `sm_89`)

### Build

```bash
git clone https://github.com/Loueor/cuda-hook-crypto.git
cd cuda-hook-crypto

make CUDA_HOME=/usr/local/cuda-13.0 GPU_ARCH=sm_89 noreg-release
sha256sum -c build/sm_89/cuda13-noreg/SHA256SUMS
```

The release bundle is written to:

```text
build/sm_89/cuda13-noreg/
├── libhook_sm_89_cuda13_noreg.so
├── BUILD-INFO.txt
└── SHA256SUMS
```

### Run with copy and UVA protection

```bash
export LD_PRELOAD="$PWD/build/sm_89/cuda13-noreg/libhook_sm_89_cuda13_noreg.so"
export HOOK_ENABLE_COPY=1
export HOOK_ENCRYPT_COPY=1
export HOOK_UVA_ENCRYPT=1
export HOOK_UVA_LAUNCH_SCAN=1

your_cuda_application --your-options
```

For observation without UVA shadow protection:

```bash
export HOOK_UVA_ENCRYPT=0
export HOOK_UVA_LAUNCH_SCAN=1
export HOOK_UVA_BACKTRACE=1
```

Do not combine `HOOK_PASSTHROUGH=1` with `HOOK_UVA_ENCRYPT=1`; that conflicting
configuration is a known correctness issue.

## Protection model

### Explicit HtoD

```text
application host plaintext
        ↓ CPU AES-GCM
pinned ciphertext staging
        ↓ PCIe ciphertext copy
device ciphertext
        ↓ GPU authenticate + decrypt
application device plaintext
```

### Explicit DtoH

```text
application device plaintext
        ↓ isolated device staging
GPU AES-GCM
        ↓ PCIe ciphertext copy
pinned host authentication staging
        ↓ CPU authenticate + decrypt
commit to application buffer only after authentication succeeds
```

### Direct mapped-UVA

```text
application host shadow
        ↓ encrypt
hidden mapped ciphertext backing
        ↓ ciphertext HtoD + GPU authentication
temporary device plaintext T
        ↓ application kernel uses T + offset
authenticated write-back
        ↓
application host shadow
```

Failures are intended to be fail-closed: unauthenticated DtoH bytes are not committed
to the application destination, and unsupported protected Graph shapes return an
explicit CUDA error rather than falling back to plaintext.

## Coverage

| PCIe-relevant path | Current status |
| --- | --- |
| 1D HtoD/DtoH Driver copies | Protected; sync, async, generic, `_ptds`, `_ptsz` |
| Validated 2D/3D Driver copies | Protected; current per-row/slice overhead remains high |
| CUDA Graph root HtoD / leaf DtoH memcpy | Protected per replay with fresh nonce |
| Other potentially cross-PCIe Graph memcpy shapes | Fail-closed |
| Graph direct mapped-pinned UVA | Graph-native persistent shadow plan implemented |
| Ordinary-launch direct mapped-pinned UVA | Implemented, but affected by the parameter-restoration defect below |
| HOST/HOST_NUMA-backed VMM direct access | Observed or rejected; transparent protection not implemented |
| Managed-memory migration/direct access | Observed or rejected; transparent protection not implemented |
| DEVICE-backed VMM local GPU access | Observed; not classified as PCIe merely because VMM APIs are used |
| Arbitrary nested/descriptor/device-stored pointer graphs | Not fully transparent |

## Tested framework workloads

CUDA 13 model regressions include vLLM 0.26 and SGLang 0.5.16 with sequential,
long-prompt, and four-way concurrent requests. Both engines exercised CUDA Graph
launches, while the tested model's measured host↔device traffic remained outside
Graph memcpy nodes and continued through the ordinary protected copy path.

See [engine-matrix-native-async-20260818.md](engine-matrix-native-async-20260818.md)
and [graph-uva-async-context-multiexec-20260819.md](graph-uva-async-context-multiexec-20260819.md)
for exact workloads and counters.

## Repository layout

| Path | Purpose |
| --- | --- |
| `hook_main/` | interposition framework, dispatch, crypto helpers, CUKEX binding |
| `hook_copy/` | explicit copy and CUDA Graph memcpy protection |
| `hook_uva/` | mapped/Managed/VMM registry, launch scanning, shadow/write-back |
| `hook_cubin/` | cubin/fatbin parsing, load, patch, JIT, and launch handling |
| `cukex/` | CPU↔GPU key agreement and integrity-bound session establishment |
| `aes/` | device AES-GCM-128 implementation |
| `Integrity_verification/` | checksum cubin generation and SASS integrity tooling |
| `tools/` | correctness, lifecycle, throughput, and plotting utilities |
| `results/` | tracked benchmark summaries |

## Documentation

Start with the current-state documents; historical logs are background only.

| Document | Contents |
| --- | --- |
| [CURRENT-HANDOFF.md](CURRENT-HANDOFF.md) | authoritative continuation point and current priorities |
| [UVA-current.md](UVA-current.md) | mapped pinned, Managed, VMM, provenance, and shadow design |
| [graph-memcpy-protection-20260818.md](graph-memcpy-protection-20260818.md) | Graph memcpy protection and replay semantics |
| [graph-uva-async-context-multiexec-20260819.md](graph-uva-async-context-multiexec-20260819.md) | Graph-native mapped-UVA, async errors, contexts, and multi-exec slots |
| [api-throughput-20260819.md](api-throughput-20260819.md) | complete three-mode API benchmark |
| [docs/implementation-reference.md](docs/implementation-reference.md) | extended implementation and environment-variable reference |

## Known limitations

1. **Ordinary mapped-UVA launch parameter restoration:** the scanner currently
   replaces `kernelParams[i]` with a temporary device pointer but does not restore the
   application's original pointer after launch. Applications that reuse the same
   argument storage can bypass subsequent registry hits. This is the highest-priority
   correctness fix.
2. **Passthrough/UVA configuration conflict:** `HOOK_PASSTHROUGH=1` with
   `HOOK_UVA_ENCRYPT=1` can shadow an allocation while skipping Graph lifecycle
   handling. Treat this combination as invalid.
3. **HOST-backed VMM and Managed memory:** lifecycle and provenance are tracked, but
   transparent direct-PCIe protection is not yet implemented.
4. **Pointer-graph completeness:** kernel arguments hidden inside device structures,
   third-party descriptors, IPC/external-memory objects, or device-persisted pointers
   may not be visible to the direct-argument scanner.
5. **Graph scope:** child-Graph direct UVA, primary-context reset/release, multi-GPU
   stress, and real asynchronous Driver-error quarantine/recovery need more testing.
6. **Performance:** 2D/3D transactions need coalescing; HtoD needs greater CPU/GPU
   overlap; DtoH is dominated by GPU encryption, CPU authentication, and host commit.

## Project status

Artifact used for the published benchmark (authoritative development build):

```text
SHA-256: 7008fe53829ce3427751ffff3ee086dfc3fc29d5a1e16a85cc6626dafc09167a
```

Release bundles carry their own `SHA256SUMS`; use that manifest to verify a local
checkout because a separately rebuilt or repackaged binary will have a different hash.

The CUDA 13 nvcc host-stub/fatbin registration issue is intentionally frozen. Current
development and experiments should use the noreg Driver-only host path and keep that
issue separate from UVA, Graph, and PCIe protection work.
