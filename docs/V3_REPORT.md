# SiliGemma-3.0 Verification Report (`google/gemma-4-E4B-it`, `.slgb v4`)

- **Hugging Face Release:** [`ahrazzle/SiliGemma-3.0`](https://huggingface.co/ahrazzle/SiliGemma-3.0) (`Standard-Stack Release`, Apache-2.0)
- **Primary Weight Artifact:** `gemma4_e4b_farkas_v4.slgb` (`3,042,551,676 B`, SHA-256 `6cab2be2f0a6280e0b693a7edaa65e09a92502bb9ee1f5eb7f19a25a69886dd5`)
- **Two-Tier Layout:** `344` live linears (`226` at `4.5 bpw` + `118` sensitivity-upgraded at `8.5 bpw`), `54` dead KV tensors omitted, `305,561,600` `SECDED(72,64)` words (`0` clean errors)
- **Default Runtime KV Mode:** `--kv-mode 3b3b` (`H_16`/`H_32 x Had.16.3` `3bK/3bV`, exact `49/16 = 3.0625 bpw`, `256/49 = 5.2245x` compression vs BF16)

## 1. Language Modeling, Reasoning & Passkey Evaluation

All evaluations enforce `bos_token_id = 2`, newline (`\n`) WikiText-2 splitting (`12,240` target tokens, SHA-256 `fd16cf01f0a169eab90138cc4decec76424ef998798609745cf42fe1ad1e3847`), GSM8K (`11,701` target tokens, SHA-256 `5cbab3c7f5bd9a1553dfbd551b5cbe0906fd2f869f0b32d912153dec78facdfb`), 4-choice ARC-Easy (`N = 64`), and native bare-metal `sm_86` Passkey Needle (`N = 40`, `1K/2K`).

| Configuration | `WT2` (`\n`, `12,240` tok) NLL / PPL | Delta vs BF16 | `GSM8K` (`11,701` tok) NLL | Delta vs BF16 | Passkey (`N=40`) | `ARC-Easy` (`N=64`) | `B=1` / `B=16` (`T=128`, RTX 3080 Laptop) | `128K` Static Arena |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `google/gemma-4-E4B-it` BF16 | `4.8152` / `123.37` | `+0.0000` | `2.3646` | `+0.0000` | Anchor | `96.88%` (`62/64`) | Reference | N/A |
| `SiliGemma-3.0` (`BF16-KV`) | `4.8166` / `123.54` | `+0.0014` | `2.3686` | `+0.0039` | `100.00%` (`40/40`) | `95.31%` (`61/64`) | `72.38` / `458.89 tok/s` | `4,994.31 MiB` |
| `SiliGemma-3.0` (`3bK/3bV`-KV, `5.22x`) | `4.8444` / `127.03` | `+0.0293` | `2.4120` | `+0.0474` | `100.00%` (`40/40`) | `95.31%` (`61/64`) | `68.31` / `400.10 tok/s` | `3,322.14 MiB` |

- **Raw 262K Logit Cosine vs Untouched BF16 Anchor:** Canonical `0.954795` (`cos_cent = 0.978718`, exact top-1 `568/568`); held-out `N = 24` mean **`0.992656`** (vs `0.989912` uniform `4.5 bpw`, delta `+0.002744`, permutation `p = 0.060485`).
- **Calibrated Answer Log-Likelihood Rank Correlation (`N = 64`):** Spearman `rho(L_ans) = 0.9530`, `rho(L_MCF) = 0.9645`.

## 2. Bare-Metal `sm_86` SASS, SECDED, IRIS & Static `128K` Arena

- **Zero-Spill `sm_86` SASS (`bench` / `obj` / `so`):** `57` / `50` / `50` kernel entries, `max_reg = 48`, `0 B` stack frame, `0 B` local/spill, `0` `LDL`/`STL`.
- **CUDA vs PyTorch `.slgb v4` Parity:**
  - `BF16-KV`: `B = 1` min cosine `0.999427` (`6/6` top-1); `B = 16` min cosine `0.998625` (`48/48` top-1).
  - `3bK/3bV`-KV: `B = 1` min cosine `0.938155` (`5/6` top-1); `B = 16` min cosine `0.907610` (`44/48` top-1).
- **SECDED(72,64) & IRIS Runtime Integrity:** `0` clean SEC/DED errors across `305,561,600` words; 4-bit SEC `3/3` (`B=1`) & `4/4` (`B=16`); 8-bit SEC `3/3` (`B=1`) & `4/4` (`B=16`); DED rollback `3/3` + live 4-bit and 8-bit DED rollback PASS; `27/27` live multi-step IRIS; `BOS = 2` fail-closed trap; `pos = 131072` KV OOB trap; `1,000`-step `0 B` dynamic VRAM allocation delta.

## 3. Honest Disclosures

- Throughput and latency were recorded on an uncontrolled RTX 3080 Laptop GPU (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`). Laptop power and energy readings are withheld from this public repository until a controlled rerun.
- Two internal diagnostic sub-checks (`N = 24` short-prompt permutation `p = 0.0605` vs `< 0.01`, and `BF16-KV` CUDA vs BF16 PyTorch min cosine `0.999427`/`0.998625` vs `0.9995` with `100%` top-1 agreement) are recorded transparently in `docs/V3_VERDICT.json`.
