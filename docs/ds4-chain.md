# Experimental DS4 three-host inference

The `ds4-lan` fork starts at mw00/project-maya `f8cbd3e0` (1.2.19). The Linux loopback test uses synthetic tensors. A 14/15/11 split with the 1214 UD-Q2_K_XL pack ran retrieval, prefix reuse and tool calls on three CUDA devices. Reference logits and the cause of every physical read remain to be checked. Leave `MAYA_DS4_CHAIN` and `MAYA_DS4_STRICT_RESIDENT` unset for the normal pool.

## Launch contract

Use the same engine revision, model shard hashes, context, chunk size and tokenizer on all hosts. Generate each pack locally (the index contains local paths). Verify the shard hashes separately: the chain hello checks geometry, cuts and adjacent roles and does not authenticate the model or peer. The current loader expects a complete pack. Do not substitute sparse files with missing ranges.

One text conversation, one GPU per host. Start the tail first. Chain listeners bind IPv4 loopback. Forward each port over a private authenticated tunnel: on the relay forward `127.0.0.1:18093` to the tail's `127.0.0.1:8093`; on the front forward `127.0.0.1:18092` to the relay's `127.0.0.1:8092`. Use `ssh -NT -o ExitOnForwardFailure=yes -L ...` with verified host keys. Keep pool sockets private. They have no authentication.

Common environment for the strict GGUF trial:

```sh
export MAYA_DS4_CHAIN=15,30 MAYA_POOL_SKIP_DENSE=1 MAYA_POOL_TIMEOUT_MS=60000
export MAYA_DS4_STRICT_RESIDENT=1 DS4_REQUIRE_ALL_RAM=1 DS4_COPY_PIN=1
export MAYA_MIXED_TRACE=1
unset MAYA_MIXED_FRONT MAYA_DS4_COPY_SWAP DS4_COPY_SWAP MAYA_DS4_RAM_TIER DS4_STORE_GB
```

Add `--threads on --parallel 1 --dspark none --vision off --mmap-experts off --ssd-cache off --no-expert-cache` to each local pack command. Choose the RAM/VRAM limits and the prompt scratch allocation before launching. Additional stage arguments:

| Order | Layers | Arguments |
|---|---|---|
| 1. Tail | 30–39 and sampling | `--part-from 30 --part-serve 8093` |
| 2. Relay | 15–29 | `--part-from 15 --part-serve 8092 --remote-part 127.0.0.1:18093` |
| 3. Front | 0–14, both Engram layers | `--remote-part 127.0.0.1:18092` plus the normal input or server options |

For supervised concurrent weight loads, prepare and verify the private forwards first. On the front and relay only, set `MAYA_DS4_CHAIN_READY` to the absolute path of a **local**, initially absent regular file inside a new private per-run directory. The controller creates the relay's file after the tail passes admission and is listening, then the front's file after the relay passes those checks. Each engine waits up to 420 seconds after load, before its single downstream hello. This does not retry protocol errors. Abort the whole run on any failure or controller loss. Publish readiness only after all three stages pass their checks and a control request succeeds. Leave unset for sequential startup.

The relay owns independent upstream and downstream links. A failed downstream link requires restarting the affected chain and replaying the input. A partial stage cannot take over missing layers. TCP is required even for the loopback test. Chain mode disables CUDA graph replay.

Strict residency rejects partial CPU copies, missing CUDA registrations, helper-owned experts and incompatible storage or migration options. It disables lending VRAM experts to prompt scratch. Check the per-process counts and the CUDA-pinned bytes after load. Apply `MemorySwapMax=0` to each inference unit. This setting alone cannot verify physical residency. The default planner uses the routing profile and the available memory at startup. Separately trace model reads by file and offset after warm-up; only the two Engram tables on the front should need SSD reads.

## Opt-in 1214 prefill transport

Set `MAYA_DS4_CHAIN_PREFILL_H` identically on **all three** stages. Unset or `fp32` preserves the original protocol. `bf16` rounds only prefill `h` (nearest, ties to even) and transmits BF16; `round` does the same rounding but transmits FP32 for a quality control. Both experiments require positive acknowledgement on each link. Restart the entire chain without saved state for each mode, including rollback to FP32. Never mix sessions or reuse a prefix across modes.

Both chunk and prompt-window paths (even a one-token feed) opt in. Decode steps, verify and rollback stay unchanged. On the 1214 test geometry the hand-off shrinks from 92,192 to 51,232 bytes per transmitted row, excluding KV and headers. CPU conversion runs after D2H on the sender and before H2D on the receiver. Budget for one transient compressed frame in addition to the original receive buffers. With `MAYA_MIXED_TRACE=1` inspect `pack_ms`, `unpack_ms`, `nonfinite`, `slot_wait_ms`, `chunk_wait_ms` and each hop's `tx_bytes`. Timings overlap; measure end-to-end latency and quality separately.

## Opt-in 1214 pictures

Keep the default text launch unless testing the entire chain. For 1214, use
`MAYA_DS4_CHAIN_IMAGE_TOKEN=129264` on **all three** stages and a matching vision pack
and `--vision on` on the front only. Build its separate index with the 1214
`vision/vision.{bin,json}` pinned in `tools/ds4/download_1214.json`, keeping the text
shards and tokenizer identical. Keep `--vision off` on the relay and tail.
All stages must have their layers' `ffn.gate.bias_vl`. Verify the front actually reports
`INFO vision=ds4`; a tower load failure can leave it text-only. Budget about 926 MiB
additional pinned host memory plus image buffers on the front and check the logged
vision room and lender (prompt scratch when large enough) against the GPU budget.

v4 (no lookup) and v5 (suffix lookup) negotiate the token ID on both links. The front
encodes the GENI RGB file locally. The normal activation and KV frames carry its result.
Within chunk/window headers only, the bitwise complement of the image token marks a real
span row. The receiving stage restores the ID **before** forwarding it, skips Engram on
that row and selects the vision routing bias. The relay re-tags the same positions. A
literal ID in text or a suffix draft is not a picture. Tags last one forward call; the
compressed IDs retain the Engram boundary. No other framing changes. The legacy mixed
pool still rejects GENI; text chains keep v2/v3.

## Prompt lookup

Use `--suffix-draft 0` on all three stages for the v2 baseline. For speculative prompt lookup use the same positive value (e.g. 3) on all stages. This selects v3, which reserves rollback buffers and rejects peers without verification support. The front proposes continuations from matching suffixes already in the conversation. Each stage runs its own layers over the proposed window. The tail verifies and returns the accepted prefix length and next token; the relay and front roll back rejected positions. Collect the `prompt lookup:` diagnostics and time complete tasks. DSpark proposals remain disabled unless all stages explicitly opt in below.

## Tail-local DSpark (experimental, text only)

Use the same version on **all three** stages. This opt-in is for a 1214 Flash GGUF, one explicit GPU on each host (`--gpus 0 --tp 1 --threads on --parallel 1 --vision off`), strict residency or its guarded adaptive SSD variant. The trunk packs on front and relay must have DSpark geometry but **no** MTP tensors. On the tail only, build a fresh index with the same trunk and tokenizer and `tools/ds4/pack_gguf.py --drafter /path/to/dspark-xs2.json`; check the verified drafter file and manifest against their published digests. The final three layers (37–39) must all run on the tail. Keep a separate index without the drafter for rollback.

* Set `MAYA_DS4_CHAIN_DSPARK=1` and `--dspark on` on every stage. Start with `--suffix-draft 0` on all three; for a combined run use the same positive suffix minimum everywhere. Do not enable sampled proposals (`DS4_DSPARK_SAMPLE`), approximate verification (`DS4_FLY_WINDOW`), or placement replay on the tail.
* Set `DS4_PIN_Q8_EMBED=1` on the tail as well as the front. Budget the second pinned table (703,283,200 bytes for 129280 × 5120 Q8_0), the XS2 file (4,251,725,568 bytes before in-memory layout changes), taps, scratch and expert displacement. The loader checks 128 distinct GPU slots per MTP block, no spare or CPU/SSD fallback; trunk masks remain 384 entries each. Confirm three `ds4 chain: MTP block` lines in the tail's verbose log. A cut of 15,25 places both Engram layers on the front (no relay Engram server or remote port) and removes one trunk layer from the tail compared with 14,24. Recompute every mask and recheck group peaks; file sizes alone do not guarantee fit.
* Protocol v6 checks the suffix mode and rejects v2/v3 peers. The tail produces up to five argmax proposals with confidences. A draft does not commit trunk state. The front chooses the verification window; every stage forwards the seed and proposed continuation through its own layers, and only the tail applies the target sampler. All stages retain the seed plus the accepted prefix, not the next token. Each upstream checks the committed position; the tail seeds MTP rings from retained rows only. It can piggyback the next block on the reply; the relay never generates proposals. A failed stage, malformed reply or inconsistent position requires chain restart, not local decoding.
* Compare the same split with no drafter and with suffix alone first. Measure emitted tokens, complete decode time, disk reads and prefill, not just acceptance. The front's `DS4_ROUND_LOG` records proposed/verified/kept counts by source. A piggybacked draft's wall time is part of the previous reply, not an independent GPU timing. The synthetic test covers protocol state, not CUDA equivalence. Check greedy IDs, cancellation and the next turn on hardware before deployment. To disable, unset the opt-in, restore `--dspark none` and the original packs, masks, cuts and Engram configuration on all stages; discard incompatible checkpoints.

## Shared system/tools prefix (text-only pilot)

Set `MAYA_DS4_CHAIN_PREFIX=1` on **all three** single-GPU stages, with `--vision off --parallel 1 --dspark none` and no ablation. Use `--suffix-draft 0` (v7) or the same positive value such as `--suffix-draft 5` (v8) everywhere. Mixed protocols fail at hello. Start all stages afresh after a disconnect. Unset the flag and restart all stages to return to v2/v3.

The trusted server must send the token position `shared=N` just before the first user turn (system/tools only). Enable its `MAYA_DS4_RESTORE_POINTS=1` and set `MAYA_DS4_RESTORE_TAIL=0`; omit `shared` when that boundary is not known. Do not pass client-supplied offsets. The engine ignores extra marks and tail cuts in this mode and disables ordinary prefix and disk slots. It keeps normal live conversation checkpoints. The first eligible text read **from zero** stops at that boundary (1024 ≤ N ≤ 262144, N shorter than the prompt). Each stage saves its own rings, compressor state, local/forwarded source rows and token history in RAM only. Reserve 384 MiB per stage: a 368 MiB serialized state cap plus IDs and temporary buffers. If any stage exceeds the cap, none saves. The snapshot survives conversation resets; other starts do not replace it.

For a hit, the supplied length and every prefix ID must match on every stage. A longer live match wins. The front waits for both downstream acknowledgements before proceeding; a mismatch within the chain, broken link or failed copy aborts the chain, never a local fallback. Verify A→unrelated B→A with a changed user turn and a one-token negative control inside the prefix. Compare the per-stage `prefix=keep` / `prefix=take` counts and sizes, the front's PP/DONE reuse count and generated token IDs. For a zero-reuse control, the engine's native `GEN ... cold=1` bypasses lookup and capture without evicting the snapshot; HTTP clients need a trusted server mapping or a fresh baseline. Keep acquisition, restore and cold timings separate.

## Combined DSpark + shared prefix (text-only v9 pilot)

Use the v6 pack, residency and draft guards above (three MTP blocks on the tail only), plus the trusted v7/v8 `shared=N` boundary and 384 MiB per-stage RAM allowance. Set **all three** on every stage:

```sh
export MAYA_DS4_CHAIN_DSPARK=1 MAYA_DS4_CHAIN_PREFIX=1 MAYA_DS4_CHAIN_DSPARK_PREFIX=1
```

Pass `--dspark on --suffix-draft 0 --vision off --parallel 1` everywhere. Leave `MAYA_DS4_CHAIN_IMAGE_TOKEN` unset; no ablation. The extra opt-in is mandatory. Both links negotiate v9, never v6 or v7/v8. Use chunks of at least 256 rows or turn chunks off. V9 disables prompt skipping, ensures the final chunk supplies the complete 128-row window (or the entire shorter input), and runs the prompt's final token separately so the preceding checkpoint includes the correct MTP rings.

A prefix transaction includes the tail's three committed rings, not precomputed proposals. It clears pending drafts and their arguments on every stage. Verify a cold control, A→B→A with a changed user turn, ordinary multi-turn checkpoint reuse, partial and full acceptance, and a downstream failure. Compare target output and per-stage prefix counts before interpreting speed. For rollback to v6 remove both prefix flags on all three stages and restart. For v7/v8 remove both DSpark flags, restore non-drafter packs, set `--dspark none` and restart.

## Adaptive residency (experimental)

For a strict GGUF chain, remove `--no-expert-cache` on each participating stage, keep the other strict settings and use:

```sh
unset MAYA_DS4_PLACEMENT DS4_CHECK_SWAPS
export MAYA_DS4_STRICT_ADAPT=1 DS4_COPY_NUMA=1 DS4_FLOW_COPY_DMA=1
export DS4_STREAM=0 DS4_STREAM_WIN=0 DS4_LAND=0 DS4_RECENT=0 DS4_CACHE_THREADS=1
```

Each stage owns one GPU and one pinned NUMA copy arena per local layer. The planner reserves a GPU slot and a pinned RAM slot for each swappable layer. Budget for both; the RAM cost versus a fixed plan includes the expert displaced by the spare GPU slot. The initial mask describes startup only. Capture it as below. Set `MAYA_DS4_INITIAL_PLACEMENT` to that plan for another adaptive trial with the same starting IDs. For a fixed control use `MAYA_DS4_PLACEMENT` instead, unset both adaptive variables and restore `--no-expert-cache`.

The existing heat policy uses the initial profile and recent window picks. A chunked prompt contributes to heat only with the separate `DS4_SETTLE_MS` setting. Each worker copies three matrices in each direction directly into its two spares. Only after stream completion can the next window switch both mappings. A rejected move keeps both old slots. See `ds4 adaptive:` in verbose logs for completed moves and rejection counts. This changes placement within the owning layer only. Expert IDs still come from the model router. CPU/GPU arithmetic and generated tokens can differ from a fixed run.

With a Q8_0 embedding, the chain front can set `DS4_PIN_Q8_EMBED=1` to pin the complete original table and expand only requested rows. Both modes use the same Q8_0 decoder and BF16 rounding. For 129280 × 5120 values this saves 620544000 host bytes; count the conversion in prefill and generation timings.

## Explicit SSD tail (experimental)

Only the tail may opt into a local SSD allowlist. Keep the other stages strict. The relay can start at 13 if it owns Engram layer 14. A 13/11/16 split uses cuts 13,24; activation source 8 crosses the first cut for layer 13. Use the adaptive settings above on all three stages, and on the tail only:

```sh
unset MAYA_DS4_STRICT_RESIDENT MAYA_DS4_INITIAL_PLACEMENT MAYA_DS4_PLACEMENT
export MAYA_DS4_SSD_ALLOWLIST="$PWD/cold13.plan" DS4_AHEAD=0
```

Keep `DS4_REQUIRE_ALL_RAM=1`: it applies to the entire remaining copy inventory. In the plan each line is a layer number, a space and one R (resident) or S (SSD) per expert, in ascending ID order. Include the entire local range once. Pin the plan digest in the launcher. Startup rejects a GPU collision, an empty selection or more than 4 GiB of actual matrix data. A conflicting strict-all flag, non-tail stage or replay fails closed. Logged placement rows contain G, R and S. Only G and R participate in adaptive exchanges. The number of S entries is independent of free memory.

The tail omits the S entries from initial copying, warm-up and predictive fetch. The CPU lane reads selected matrices through the file mapping. Chunked prefill uses the existing file staging path. Page cache hits are possible. The cumulative `ds4 SSD: request` counters cover CPU entries and prompt file items up to the next request boundary; bytes are logical matrix lengths. Compare those to physical process I/O and the flow logs. Wrapped pread alone misses mapped reads. Keep cgroup swap disabled and enforce the same runtime pressure and temperature guards.

## Adaptive SSD placement (experimental)

A chain stage can opt into a changing set of SSD experts. Use the adaptive residency settings above and a local R/S plan in the same format as the fixed tail. Each stage has its own mask. For example, on the relay:


```sh
unset MAYA_DS4_STRICT_RESIDENT MAYA_DS4_SSD_ALLOWLIST MAYA_DS4_INITIAL_PLACEMENT MAYA_DS4_PLACEMENT
export MAYA_DS4_SSD_INITIAL="$PWD/relay.plan" DS4_AHEAD=0 MAYA_DS4_PROMPT_SKIP=0
export MAYA_DS4_DISK_SKIP_W=0 MAYA_DS4_RAM_SKIP_W=0 MAYA_DS4_SKIP_TOPP=0
```

Keep `DS4_REQUIRE_ALL_RAM=1`. Every expert outside the initial S set must have a GPU slot or a verified pinned copy. The mask fixes the number and bytes of SSD experts **per layer** for the lease. The default stage ceilings are 2, 2, 4 GiB (front, relay, tail). An explicit `MAYA_DS4_SSD_LIMIT_MIB` can select 1–10240 MiB on the front, 1–6144 MiB on the relay and 1–4096 MiB on the tail. The office test uses 4096, 3072, 4096. The higher opt-in bounds let active desktops reserve more system RAM. The fixed tail policy retains its own 4 GiB cap. The initial selection must fit the limit and avoid every GPU ID. Fixed allowlists still apply only to the tail. Strict-all, fixed placement, initial GPU replay, legacy copy swapping, helper ownership, fewer routed experts, weight skips and prompt skipping are incompatible with adaptive SSD mode.

The router stays unchanged. A selected file expert is available immediately through the normal CPU mapping or the chunk reader. The SSD policy observes new routing counts, independently of the GPU policy. At intervals of at least eight positions the score decays by 10% per 256 decode positions or 25% per chunked prompt call. A prompt contributes at most one point per expert; an incoming expert needs at least 1.5 points, fresh demand and a gain over a same-layer RAM victim. Speculative flow reads exclude SSD IDs. Ordinary filesystem caching can still affect physical reads.

One background read per stage can fill a spare. The SSD reservation and the GPU writer exclude each other until the file worker completes or the GPU stream has been fenced. Only the owner between inference windows can publish a move. It checks the reservation, slot identities, complete three-matrix read and unchanged victim count. An incomplete or obsolete read leaves both old mappings in place. The outgoing expert already exists in the immutable pack. Its RAM slot becomes the next spare; there is no write-back. A later RAM-to-GPU exchange is a separate operation. Unloading discards this placement history.

With `--verbose`, `ds4 tier:` records SSD moves and cumulative request-boundary counters (including successful matrix bytes for promotion reads). `MAYA_DS4_TIER_TRACE=1` additionally prints every completed GPU exchange, allowing offline replay against the startup masks. `ds4 SSD:` counts logical CPU and prompt demand separately. Take another request to snapshot the preceding one. Physical reads, mapped accesses, promotion reads and model demand are distinct measurements.

## Replaying a placement

With strict residency, chain mode and `--verbose`, capture the actual local ID masks separately for each stage after a successful run:

```sh
awk '/^ds4 placement: / {print $3, $4}' engine.log > stage.plan
export MAYA_DS4_PLACEMENT="$PWD/stage.plan"
```

Each line holds a zero-based layer number and one letter per expert ID in ascending order: G for GPU, R for pinned host RAM. Include every local layer in order and no other rows. Keep the same verified model and profile. The profile still controls ordering within a tier. This option requires one GPU per stage, one layout per layer and uniform expert counts. A malformed plan, insufficient GPU budget or changed assignment fails startup. Retain a memory margin when capturing the plan. Unset the variable to run the planner again.

With a separate local `--profile-out FILE` and `--profile-readonly` on each stage, the part servers snapshot their cumulative route counts at the next request boundary. Send one more request before collecting the files. Keep only each stage's own layer range when merging counts.

The front owns token embeddings, the tail owns the output projection, and a single-GPU stage keeps the compressed KV sources it produces, uses or forwards. Rebuild all stages together; discard persisted KV snapshots from other splits or builds.

## Moving layer 14 to the relay

If the front is short of host memory, try `MAYA_DS4_CHAIN=14,29` on all three hosts, with `--part-from 14` on the relay and `--part-from 29` on the tail. This assigns layer 14 to the relay. To keep its random SSD reads on the front, run `python3 tools/ds4/serve_engram.py --pack /path/to/front/pack --port 28394` there, then forward a separate port from the relay with `ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:28394:127.0.0.1:28394 relay` from the front. Verify the reverse listener is loopback-only and set `MAYA_DS4_EG_REMOTE_PORT=28394` **on the relay only**. Start with `DS4_ENGRAM_THREADS=8` there. Do not enable `DS4_ENGRAM_RAM`.

For a continuously supervised relay, add `--controller-timeout 120` to `serve_engram.py` and send newline heartbeats to its stdin every few seconds. EOF or missing heartbeats stop the service. Established readers may stay idle between batches for the lifetime of the controller. The first request and incomplete frames retain the 600-second socket timeout. A failed remote read is fatal to the relay.

The experimental reader supports the 1214 Q5_K layer-14 table with 256 values per row. Each reader has one connection and requests up to 512 noncontiguous rows by absolute shard offset. The server confines reads to aligned 176-byte rows inside this table. The protocol assumes the same verified files, little-endian hosts, private loopback and trusted local users. A failed remote read ends the relay. Record traffic on both SSH tunnels when comparing the splits.

## Regression and updates

In a build configured with `MAYA_BUILD_TESTS=ON`:

```sh
cmake --build "$build" --target ds4_pool_test ds4_chain_test ds4_strict_resident_test ds4_ssd_tier_test ds4_cache_swap_test ds4_engram_reader_test ds4_engram_remote_test
ctest --test-dir "$build" -R '^ds4_(pool|chain|strict_resident|ssd_tier|cache_swap|engram_reader|engram_remote)_test$' --output-on-failure
python3 tools/check_hip_compat.py
```

`ds4_chain_test` compiles the engine's pool implementation against synthetic device operations. Two TCP links exercise the handshake, chunk and window traffic, layer-dependent KV and activations, sampling, control messages, checkpoint/restore, reset, mismatched cuts and downstream failure. The strict tests exercise the decision rules without allocating real GPU memory.

For each upstream release, fetch `upstream`, record the candidate commit, then merge it into a disposable branch based on `ds4-lan`. Review every change to pool framing, layer selection, memory placement and pinning. Repeat the tests above, rebuild `maya-ds4` with CUDA, and smoke-test single-host and legacy two-host modes with both flags unset. Compare fixed-input greedy token IDs against a reference run using the same quantization and arithmetic. Test interruption, restore and loss of each link. Keep the previous binary and revision until these checks pass.

For each stage record peak RAM/VRAM, locked bytes, swap, model file reads, prompt tokens/s and generated tokens/s at 262144, 524288 and 1048576 context, advancing only after the previous level passes. `MAYA_MIXED_TRACE=1` prints per-stage wall times, payload bytes and waits. Relay times may include waiting for downstream replies. Intervals overlap; measure end-to-end latency at the front. `DS4_POOL_PROF=1` adds synchronization and is for diagnosis only.
