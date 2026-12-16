# EAGLE-4 with EAGLE-Harness on MI355X

This tutorial explains how EAGLE-4 speculative decoding works in TokenSpeed and
how its dynamic draft trees (EAGLE-Harness) run on AMD Instinct MI355X. It then
walks through serving Qwen3.8-27B with an EAGLE-4 draft step by step: build,
launch, smoke test, accuracy check, throughput benchmark, and verify-width
tuning.

::: warning Branch
The narrow verify widths, the 256-request tree cap, the offline verify width
table and W=0 rounds described here are in a stack of open pull requests. To
follow this tutorial, check out
[`zhenchen/t128-c-final`](https://github.com/zhentaocc/tokenspeed/tree/zhenchen/t128-c-final),
the top of the stack:

| Upstream PR | What it adds | Fork PR |
| --- | --- | --- |
| [#4328](https://github.com/lightseekorg/tokenspeed/pull/4328) | One request verifies at the narrowest captured width | [zhentaocc/tokenspeed#11](https://github.com/zhentaocc/tokenspeed/pull/11) |
| [#4659](https://github.com/lightseekorg/tokenspeed/pull/4659) | Packed batch verify, width-4 graphs | [zhentaocc/tokenspeed#29](https://github.com/zhentaocc/tokenspeed/pull/29) |
| [#4548](https://github.com/lightseekorg/tokenspeed/pull/4548) | Trees serve up to 256 requests per rank on AMD | [zhentaocc/tokenspeed#32](https://github.com/zhentaocc/tokenspeed/pull/32) |
| [#4660](https://github.com/lightseekorg/tokenspeed/pull/4660) | Offline verify width table per (batch size, context); default window 32 | [zhentaocc/tokenspeed#35](https://github.com/zhentaocc/tokenspeed/pull/35) |
| [#4661](https://github.com/lightseekorg/tokenspeed/pull/4661) | W=0 rows in the table | [zhentaocc/tokenspeed#36](https://github.com/zhentaocc/tokenspeed/pull/36) |

Static EAGLE-4 drafting (`--speculative-exec-mode -1`) and the EAGLE-Harness
base are on `main`.
:::

For the flag reference, see [Speculative decoding](../configuration/speculative-decoding.md#eagle-4).
For the tree attention and verify internals, see
[Draft-tree speculation](../design/tree-speculation.md).

## What EAGLE-4 is

### The draft model

An EAGLE-4 draft (`LlamaForCausalLMEagle4`,
`python/tokenspeed/runtime/models/llama_eagle4.py`) is an EAGLE-3 draft with
four changes, all selected by the draft's `config.json`:

| Change | Config key | Effect |
| --- | --- | --- |
| Per-aux fc norms | `fc_norm` | Each of the target's tapped hidden states (`eagle_config.eagle_aux_hidden_state_layer_ids`) is RMS-normed before the fc that merges them. |
| Normed output feedback | `norm_output` | The draft layer's normed output, not its raw residual, is the hidden state of the next draft step. |
| Sliding-window draft layer | `layer_types: ["sliding_attention"]`, `sliding_window` | The draft attends to a bounded window, so its cost stays flat at long contexts. |
| Low-rank candidate LM head | `efficient_lm_head_config` (`type: low_rank`, `rank`, `num_candidates`) | The draft scores a short list of candidate tokens instead of the whole vocabulary. |

The candidate head (`Eagle4CandidateLogitsProcessor`) works in three steps for
each draft row:

1. Project the hidden state to rank `r` (`down_proj`) and score every token of
   this rank's vocabulary shard with rank-`r` embeddings (`scores_head`).
2. Keep the shard's top `num_candidates` tokens (`eagle4_shard_topk`) and
   compute their exact logits from the full draft LM head (`gather_dot`).
3. Under tensor parallelism, all-gather the per-rank candidates and keep the
   global top `num_candidates` (`eagle4_candidate_tail`).

Logits column `j` of a row is token `candidate_ids[row, j]`. The tree drafter
(`Eagle4._score_candidates`) maps its top-k columns back to token IDs.

The layer can also take optional structures: `attn_norm` (merge the embedding
and hidden inputs through `eh_proj`), `use_rope: false` (no rotary embedding),
and `enable_moe` with `moe_architecture: nemotron_latent_relu2`. Loading
refuses any config key or checkpoint tensor that the model does not build
(`validate_draft_config`).

The draft used in this tutorial,
[`EAGLE-Corp/Qwen3.8-27B-EAGLE4`](https://huggingface.co/EAGLE-Corp/Qwen3.8-27B-EAGLE4),
has one layer (hidden size 5120, 40 heads), taps target layers 3, 31 and 59, a
4096-token sliding window, and a rank-128 candidate head with 128 candidates
over a 248,320-token vocabulary.

### EAGLE-Harness: cost-driven dynamic trees

With `--speculative-exec-mode 0`, the `EagleHarness` drafter
(`python/tokenspeed/runtime/execution/drafter/eagle_harness/`) sizes each
round's draft tree from measured costs instead of a fixed shape:

- **Tree drafting.** A round grows a node pool one depth at a time. The root is
  the last verified token, depth 1 adds its `K` children
  (`--speculative-eagle-topk`), and each later depth forwards the frontier's
  `K` best nodes as lane rows, each of which adds its `K` best children.
- **Stop and verify decisions.** After each depth, `DevicePolicy` decides on the
  GPU whether to draft another depth and how many nodes to verify. It compares
  the expected accepted length (from the draft's ranked scores) against the
  measured verify and draft cost of the batch size and context. These are
  EAGLE-4's decisions, computed by kernels, so a round needs no host
  synchronization. `--speculative-compute-intensity` selects the policy tier
  (`high_intensity` or `low_intensity` for trees).
- **Verify and acceptance.** The finalize step ranks the pool, writes the best
  `verify_num` nodes as a verify tree in ancestor-first order, and the next
  forward's target pass verifies the tree. The accepted path is the longest
  matching root-to-node path, plus the target's own next token.
- **Narrow verify (ROCm).** The decode graph is captured at 8, 16, 32, ...
  rows per request below the full window `N`, at 4 for a batch, and at `N`
  (`decode_graph_query_capacities`). The finalize mirrors `verify_num` to a
  pinned host word (`select_verify`). The next forward replays the narrowest
  graph that holds the round's tree (`prepare_decode_graph_token_layout`),
  gathers each request's leading rows (`target_forward_context`), and pads the
  outputs back to `N` rows (`pad_verify_rows`).
- **Per-batch verify width table.** A verify width table (also called the
  Verify CAP matrix) caps each round's verify width per (live batch size,
  mean cached length bucket). Narrower verifies run faster but accept fewer
  tokens. The table is built offline from measured costs and logged
  acceptance curves (see [Step 8](#step-8-tune-the-verify-width-table)).
- **W=0.** An entry of `0` means that rounds of that batch size and context
  draft nothing: each request verifies its root alone on a one-row graph
  (plain decode), and the draft step keeps the draft's K/V and drops its
  outputs so that drafting can resume later. Large batches of short contexts
  gain from it, because the target's verify, not acceptance, bounds their
  throughput.
- **CUDA graphs.** One captured graph per (padded batch, depth) serves every
  round, because every count the kernels read is a device scalar. On CUDA,
  the depth graphs launch one another on the GPU (`DeviceChain`). ROCm has no
  device-side graph launch, so the host launches each depth's graph once that
  depth's go flag lands.

## How it is implemented

### Key files

| Path (under `python/tokenspeed/runtime/`) | Role |
| --- | --- |
| `models/llama_eagle4.py` | The draft model, its config validation and the candidate head. |
| `execution/drafter/eagle_harness/drafter.py` | `Eagle4` (static trees) and `EagleHarness` (dynamic trees, narrow verify, W=0 rounds). |
| `execution/drafter/eagle_harness/device_policy.py` | `DevicePolicy`: the on-device stop and verify decisions. |
| `execution/drafter/eagle_harness/device_chain.py` | `DeviceChain`: GPU-side launch of depth graphs (CUDA). |
| `execution/drafter/eagle_harness/lanes.py` | The draft attention's lane inputs for EAGLE-4 trees. |
| `execution/drafter/eagle_harness/config.py` | `EagleHarnessConfig` from the server arguments, including the default verify window. |
| `execution/drafter/eagle_harness/cost.py` | Loading and processing the measured cost data. |
| `execution/drafter/eagle_harness/measurement.py`, `measure_run.py` | Exec mode 2 cost measurement and its driver. |
| `execution/drafter/eagle_harness/verify_caps.py` | Verify width tables: parsing, lookup order, shipped tables (`MEASURED_W_TABLES`). |
| `execution/drafter/eagle_harness/accept_stats.py`, `round_stats.py` | Acceptance curves and round counts logged for tuning. |
| `execution/drafter/eagle_harness/offline_w.py` | The offline verify width table builder. |
| `execution/drafter/eagle_harness/tree_verify.py` | Sampled-tree verify by rejection sampling. |
| `layers/attention/backends/paged/mha.py` | The `mha` backend, which supports root-only verify for W=0 (`root_verify_decode_supported`). |

### One decode round

1. **Forward `n` (decode graph).** The target verifies the tree from the
   previous round on the narrowest captured width that holds it, accepts the
   longest matching path, and commits the accepted tokens. Inside the same
   graph, `draft` runs the draft's first step, which seeds the node pool with
   the root's children and depth 1's lanes.
2. **Round stream.** `begin_round` makes depth 0's decision. Then, for each
   depth `d` whose go flag is set, `DevicePolicy` decides from the previous
   depth's work deltas, and the depth's graph drafts. On ROCm the host launches
   each depth graph after its go flag lands in pinned memory.
3. **Finalize.** The policy ranks the pool, `select_verify` sizes the verify
   (`verify_num`, capped by the verify width table for this batch size and
   context), and the verify tree is written as the next forward's input.
   `verify_num` is mirrored to a pinned host word.
4. **Forward `n + 1`.** `complete_round` joins the round stream, the host reads
   `verify_num`, picks the verify graph width, and the cycle repeats. When the
   table's entry for the batch is W=0, the host skips the round's depths and
   the next forward verifies the root alone.

### Server flags

| Flag | Value in this tutorial | Notes |
| --- | --- | --- |
| `--speculative-algorithm` | `EAGLE4` | |
| `--speculative-draft-model-path` | The draft directory or repo ID | |
| `--speculative-exec-mode` | `0` | `-1` static trees, `0` EAGLE-Harness, `1` evaluation runs, `2` cost measurement. |
| `--speculative-eagle-topk` | `4` | Trees take 2, 4 or 8. |
| `--speculative-num-steps` | `12` | Maximum draft depth (2 to 32). |
| `--speculative-compute-intensity` | `high_intensity` | `low_intensity` for trees, `chain_intensity` for chains. |
| `--speculative-num-draft-tokens` | Unset (window 32) | The verify window. An EAGLE-Harness tree defaults to 32, or narrower if its cost data measured only narrower widths. The server logs the window it picks. |
| `--speculative-data-path` | The run directory | Holds the cost data and, optionally, `w_table_h<W>.json`. |
| `--max-cudagraph-capture-size` | `256` | Batches above it run eagerly, verify the full window and take no table cap. The default is 80. |
| `--max-num-seqs` | `256` | Trees serve at most 256 requests per rank on AMD. |
| `--attention-backend` | `mha` | W=0 rounds need it. |

Environment variables used for tuning:

| Variable | Effect |
| --- | --- |
| `TOKENSPEED_EAGLE_HARNESS_W_TABLE` | Inline JSON or a JSON file path that overrides the verify width table (empty string: no table). |
| `TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS=1` | Logs the acceptance curves. It needs round stats on, and the server runs no table while it logs. |
| `TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=N` | Rank 0 logs round counts per batch size every `N` rounds. |

## Step by step

The commands below use these placeholders:

```bash
export TARGET=/path/to/Qwen3.8-27B            # BF16 checkpoint
export DRAFT=/path/to/Qwen3.8-27B-EAGLE4      # EAGLE-Corp/Qwen3.8-27B-EAGLE4
export RUN=/path/to/eagle4_run_h32            # EAGLE-Harness run directory
export PORT=8000
```

### Step 1: Build the container

The EAGLE-Harness stack is not in the nightly wheels yet, so build an image from
the branch checkout with the repository's AMD Dockerfile:

```bash
git clone https://github.com/zhentaocc/tokenspeed.git
cd tokenspeed
git checkout zhenchen/t128-c-final
docker build -f docker/Dockerfile.amd -t tokenspeed-eagle4:rocm .
```

`docker/Dockerfile.amd` starts from
`lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.13.0-gfx950`, upgrades
PyTorch to 2.14.0 for ROCm 7.2, and installs `tokenspeed-kernel-amd`,
`tokenspeed-kernel`, the engine and the runtime from the checkout.

Start a container with the GPU you want to use. To expose one GPU, pass
`/dev/kfd` and that GPU's render node only:

```bash
docker run -d --name eagle4 --entrypoint "" \
  --device /dev/kfd --device /dev/dri/renderD128 \
  --group-add video --group-add $(stat -c %g /dev/dri/renderD128) \
  --security-opt seccomp=unconfined --cap-add SYS_PTRACE \
  --shm-size 64g --ipc private \
  -v "$TARGET:$TARGET:ro" -v "$DRAFT:$DRAFT:ro" -v "$RUN:$RUN" \
  tokenspeed-eagle4:rocm sleep infinity
docker exec -it eagle4 bash
```

Replace `renderD128` with the render node of your GPU
(`/dev/dri/by-path/pci-<BDF>-render`). Run the remaining steps inside the
container.

### Step 2: Get the weights

- Target: `Qwen3.8-27B` in BF16. Its layers alternate GDN linear attention and
  full attention, and its forward returns the layer taps EAGLE-4 needs.
- Draft: `EAGLE-Corp/Qwen3.8-27B-EAGLE4`.

Download them with `huggingface-cli download` or point `TARGET` and `DRAFT` at
existing local copies. A local path or a repo ID works for both.

### Step 3: Prepare the cost data

EAGLE-Harness reads its cost data from `--speculative-data-path`. Measure it
once per (target, draft, GPU, draft shape, TP size, attention backend, KV cache
dtype) with the exec mode 2 driver. For window 32 and batches up to 256:

```bash
python3 -m tokenspeed.runtime.execution.drafter.eagle_harness.measure_run \
  --model $TARGET --draft-model $DRAFT --run-dir $RUN --tp-size 1 \
  --attention-backend mha --kv-cache-dtype auto \
  --compute-intensity high_intensity --topk 4 --num-steps 12 \
  --num-draft-tokens 32 --max-bs 256 --context-stop 8192 \
  --max-cudagraph-capture-size 256 --mamba-ssm-dtype float32
```

`--num-draft-tokens` is the widest verify the data serves. Pass the server's
`--max-cudagraph-capture-size` at every step. `--start-bs` resumes from a
batch size. `--fast` takes fewer attention repetitions and context points but
checks them against a stricter convergence bar, so on a noisy node it can
stop with `batch N stayed unstable`; rerun without it. At window 32 on MI355X,
batches of 192 and 256 run out of memory past 8k context, so keep
`--context-stop 8192` for them (or measure them in a separate run with
`--start-bs 192`).

The run directory then holds `config/`, `test/` (raw samples) and `cost/`
(processed costs). The cost data should cover the batch sizes you serve: a
larger batch uses the largest measured batch's costs.

### Step 4: Launch the server

```bash
tokenspeed serve $TARGET \
  --dtype bfloat16 --max-model-len 32768 --disable-kvstore \
  --gpu-memory-utilization 0.85 --reasoning-parser qwen3 \
  --sampling-backend greedy --mamba-ssm-dtype float32 \
  --attention-backend mha --port $PORT \
  --max-num-seqs 256 --max-cudagraph-capture-size 256 \
  --speculative-algorithm EAGLE4 --speculative-draft-model-path $DRAFT \
  --speculative-eagle-topk 4 --speculative-num-steps 12 \
  --speculative-exec-mode 0 --speculative-compute-intensity high_intensity \
  --speculative-data-path $RUN
```

For multiple GPUs, add `--tensor-parallel-size N` and use cost data measured
with `measure_run --tp-size N`.

During startup, check these log lines:

```text
EAGLE-Harness tree: verify window 32 (--speculative-num-draft-tokens default)
EAGLE-Harness verify width table (measured): step 1024: 5:[16] 16:[8] 192:[0, 0, 0, 0, 0, 0, 0, 0, 8]
EAGLE-Harness W=0 rounds from 192 requests
```

`(measured)` means that the server runs the table shipped for Qwen3.8-27B with
EAGLE-4 on MI355X at window 32, because `$RUN` holds no `w_table_h32.json`.
A table that you build in Step 8 is read from the run directory instead.

Startup includes capturing the decode graphs and per-depth draft graphs for
every padded batch up to 256. On one MI355X with the weights in the page
cache, the server was ready about 4.5 minutes after launch.

Wait for readiness:

```bash
until curl -sf http://127.0.0.1:$PORT/readiness > /dev/null; do sleep 5; done
```

### Step 5: Smoke test

```bash
curl -s http://127.0.0.1:$PORT/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"$TARGET\",
       \"messages\": [{\"role\": \"user\", \"content\": \"What is 17 * 23? Answer briefly.\"}],
       \"max_tokens\": 256, \"temperature\": 0,
       \"chat_template_kwargs\": {\"enable_thinking\": false}}"
```

The model name is the served model path unless you set `--served-model-name`.
The reply's `content` is `391`.

### Step 6: Check accuracy on GSM8K

`test/single_request_benchmark/gsm8k_decode.py` sends GSM8K test questions
(greedy, streamed), checks the last `\boxed{}` answer, and reports the decode
rate per request and the output throughput per GPU. It needs `huggingface_hub`
and `pyarrow` in the client environment and reads the dataset through the
Hugging Face cache (`HF_HOME`):

```bash
python3 -m pip install huggingface_hub pyarrow
python3 test/single_request_benchmark/gsm8k_decode.py \
  --base-url http://127.0.0.1:$PORT --model $TARGET --config eagle4-h32 \
  --num-prompts 200 --concurrency 1 32 --max-tokens 2048 \
  --chat-template-kwargs '{"enable_thinking": false}' \
  --min-accuracy 0.9 --num-gpus 1 --timeout-s 1800 \
  --output gsm8k_eagle4.jsonl
```

It runs the prompts once per `--concurrency` value and exits with status 1
when an accuracy falls below `--min-accuracy`. Use `--num-prompts 1319` for the
full test split. Greedy verification commits only tokens that the target
itself picks, so the accuracy should match a run without speculation within
noise.

On one MI355X (TP1, window 32, the shipped table), the first 200 questions
gave:

| Concurrency | Correct | Decode tok/s per request (mean) | Output tok/s per GPU |
| --- | --- | --- | --- |
| 1 | 195/200 (0.975) | 507 | 457 |
| 32 | 192/200 (0.960) | 141 | 3388 |

Accuracy can differ slightly between concurrencies because the verify width,
and with it the floating-point reduction order, changes with the batch.

### Step 7: Measure throughput

The same script's CSV block reports, per concurrency, the mean decode rate per
request (`Latency (tps/user)`) and the output throughput per GPU
(`Throughput (tps/gpu)`). For a baseline, restart the server without the
`--speculative-*` flags (keep the same `--max-num-seqs` and
`--max-cudagraph-capture-size`) and run the same command.

When you compare runs:

- Serve one client concurrency per server and set `--max-num-seqs` to it, so
  that the batch size the table and the policy see matches the load.
- Add `--disable-prefix-caching` for repeated benchmark passes over the same
  prompts.
- Expect about ±5% noise between server restarts on the same configuration.

### Step 8: Tune the verify width table

Build a table when your target, draft, GPU, TP size or verify window differs
from the shipped ones, or when your workload's acceptance differs from chat,
math and coding. The full procedure is in
[Verify width table](../configuration/speculative-decoding.md#verify-width-table-verify-cap-matrix).
In short:

1. Measure the cost data into `$RUN` (Step 3).
2. Serve on `$RUN` with the acceptance curves logged, and run a representative
   benchmark at each concurrency you serve, one log per run:

   ```bash
   TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS=1 TOKENSPEED_EAGLE_HARNESS_ROUND_STATS=200 \
     tokenspeed serve $TARGET ... --speculative-data-path $RUN > acc_c64.log 2>&1
   ```

   The server logs that it runs no table while it calibrates. For W=0, repeat
   the large-batch runs with every round at W=0
   (`TOKENSPEED_EAGLE_HARNESS_W_TABLE='{"step": 1024, "caps": {"1": [0]}}'`)
   into logs such as `acc_w0_c128.log`. Without these logs, no row is W=0.

3. Build the table:

   ```bash
   python3 -m tokenspeed.runtime.execution.drafter.eagle_harness.offline_w \
     build --run-dir $RUN --accept-log acc_*.log --max-cudagraph-capture-size 256
   ```

   It scores each width by accepted tokens per round millisecond, prints the
   table and writes `$RUN/w_table_h32.json`. Other options: `--out`,
   `--verify-num`, `--step`, `--max-context` and `--min-rounds`.

4. Restart the server on `$RUN`. It logs
   `EAGLE-Harness verify width table (...)` with the table it reads.

To try a table without writing it, pass it inline:

```bash
TOKENSPEED_EAGLE_HARNESS_W_TABLE='{"step": 1024, "caps": {"24": [8], "96": [0, 0, 0, 8]}}' \
  tokenspeed serve $TARGET ...
```

This example caps the verify at width 8 from 24 requests, and runs W=0 from 96
requests while the batch's mean prompt is below 3072 tokens. A batch reads the
row of the largest batch size not above it (no cap below the first row) and
the entry of its mean cached length divided by `step` (the last entry for
longer contexts).

The server picks the table in this order:

1. `TOKENSPEED_EAGLE_HARNESS_W_TABLE`, when set.
2. No table while `TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS` is on.
3. `$RUN/w_table_h<W>.json` for the server's window `W`, else `$RUN/w_table.json`.
4. The shipped table for (target, window, GPU) in `verify_caps.py`:
   `{"24": [8], "128": [0, 8]}` at window 16 and
   `{"5": [16], "16": [8], "192": [0, 0, 0, 0, 0, 0, 0, 0, 8]}` at window 32,
   both with step 1024, for Qwen3.8-27B on MI355X. They were measured at TP1;
   the lookup key has no TP size.
5. `$RUN/w_table_h<W'>.json` of another window.
6. None: tree rounds verify their full width, and the server warns.

For a quick end-to-end check of the loop, a small scope is enough. On one
MI355X, `measure_run` with `--max-bs 4 --context-stop 2048` took about three
minutes. A calibration server then answered 64 GSM8K questions at concurrency
4 and logged lines such as:

```text
EAGLE-Harness: TOKENSPEED_EAGLE_HARNESS_ACCEPT_STATS calibrates the acceptance curves at the full width: no verify width table (...)
EAGLE-Harness accept curves: bs4 w16 24r 21.10ms 96q [1:1.000/1.001 2:1.927/1.932 4:3.521/3.631 8:5.896/6.440 16:8.521/9.693] | bs4 w32 ...
```

Each curve entry is `width:actual/predicted` accepted tokens per request at
that width. `offline_w build` printed the scores per width and wrote
`{"step": 1024, "caps": {"4": [32]}, "window": 32, ...}`: on GSM8K at four
requests, width 32 (7.92 tokens in 20.7 ms) beat widths 16 and 8. A real
table needs curves from your own workload at every concurrency you serve.

## Reference numbers

The numbers below are output tokens per second from the pull requests' test
runs on MI355X at TP1: Qwen3.8-27B (BF16) with the EAGLE-4 draft above, greedy
sampling, `mha` attention, top-k 4, 12 steps, high intensity, and
`--max-cudagraph-capture-size` equal to `--max-num-seqs`. H16 and H32 are
verify windows of 16 and 32. cN is a client concurrency of N. W60 is every
20th conversation of the SPEED-Bench qualitative split (60 multi-turn
conversations, up to 1024 new tokens), and W60x4 and W60x8 are W60 copied 4
and 8 times to keep 128 and 256 requests in flight. Expect about ±5% between
server restarts.

| Change | Configuration | Before | After |
| --- | --- | --- | --- |
| One request verifies at the narrowest width ([#4328](https://github.com/lightseekorg/tokenspeed/pull/4328)) | H32, W60 c1 | 229.6 | 251.9 (+9.7%) |
| Packed batch verify ([#4659](https://github.com/lightseekorg/tokenspeed/pull/4659)), width 8 from 16 requests | H16, W60 c32 | 1931 (`main`) | 2175 (+12.6%) |
| Trees serve 256 requests per rank ([#4548](https://github.com/lightseekorg/tokenspeed/pull/4548)) | H16, W60x4 c128 / W60x8 c256 | 2467 / 2560 (32 per rank) | 3056 / 3419 |
| Prefill-only rounds capped by the joined batch size ([#4660](https://github.com/lightseekorg/tokenspeed/pull/4660)) | W60x8 c256 | 4081 | 4424 (+8.4%) |
| W=0 rows ([#4661](https://github.com/lightseekorg/tokenspeed/pull/4661)) | H32, W60x8 c256 (63% of rounds at W=0) | 4351 | 4800 (+10.3%) |

With every round at W=0, the greedy output of single requests matched decoding
without speculation token for token (7 of 7 prompts).

The shipped verify width tables were measured at TP1. On TP2 and TP4, measure
the cost data with `--tp-size` and build a table for that size into the run
directory, which takes precedence over the shipped one. In runs of the
integration branch
[`zhenchen/t161-final`](https://github.com/zhentaocc/tokenspeed/tree/zhenchen/t161-final)
(this stack plus tuned GEMMs and per-TP tables; see
[zhentaocc/tokenspeed#42](https://github.com/zhentaocc/tokenspeed/pull/42) and
[zhentaocc/tokenspeed#43](https://github.com/zhentaocc/tokenspeed/pull/43)),
full GSM8K (1319 questions, greedy) scored 0.9613 at TP2 and 0.9606 at TP4
with EAGLE-4, against 0.9568 without speculation.

## Troubleshooting and known limits

- **`no verify width table for this target ... tree rounds verify their full width`.**
  No table applies to this target, window and GPU. Build one (Step 8) or set
  `TOKENSPEED_EAGLE_HARNESS_W_TABLE`.
- **`W=0 rounds from N requests, which no decode graph serves: none`.** The
  table's W=0 rows start above `--max-cudagraph-capture-size`, so those
  batches run eagerly and draft. The shipped tables need a capture size of at
  least 128 (window 16) or 192 (window 32).
- **`W=0 rounds need host-launched greedy rounds ...` or the root-verify
  warning.** W=0 needs greedy trees on narrow verify graphs and the `mha`
  attention backend; sampled trees and full-window verifies run without it.
- **Batches above 80 are slow.** Without `--max-cudagraph-capture-size`, they
  run eagerly, verify the full window and take no table cap. Raise it, and
  measure the cost data with the same value.
- **`measure_run` runs out of memory.** At window 32, batches of 192 and 256 run
  out of memory past 8k context on MI355X. Use `--context-stop 8192` or a
  separate `--start-bs 192` run.
- **The draft fails to load.** `validate_draft_config` refuses config keys and
  checkpoint tensors the model does not build. The target must return layer
  taps (for example, Qwen3.8); targets such as Qwen3 refuse EAGLE-4 drafts at
  startup.
- **Scope.** On ROCm, draft trees run on the `mha` backend with BF16 KV (or
  unit-scale FP8 E4M3 KV on gfx950), and do not support structured output,
  pipeline parallelism, prefill/decode disaggregation or attention data
  parallelism. Vocabulary-sharded logits and DP sampling verify the full
  window. See
  [Draft-tree speculation: Scope](../design/tree-speculation.md#scope).
- **Sampled trees.** `--enable-speculative-sampling` needs the `flashinfer` or
  `triton` sampling backend and at most 1024
  `--max-num-seqs * --speculative-eagle-topk` rows. Sampled trees run no W=0
  rounds.
- **Cost data mismatch.** Serve with the same draft shape, TP size, attention
  backend, KV cache dtype and state dtype as the measurement, and set
  `--speculative-num-draft-tokens` explicitly across nodes.
- **Noisy neighbors.** Running a GEMM tuning job or another server on the same
  node can distort timings and the measured cost data. Measure on an otherwise
  idle node.
