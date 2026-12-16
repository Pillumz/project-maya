# Experimental DS4 three-host inference

The `ds4-lan` fork starts at mw00/project-maya `f8cbd3e0` (1.2.19). The Linux loopback test uses synthetic tensors. Real GPU equivalence, memory fit, disk traffic and throughput still require validation. Leave `MAYA_DS4_CHAIN` and `MAYA_DS4_STRICT_RESIDENT` unset for the normal pool.

## Launch contract

Use the same engine revision, model shard hashes, context, chunk size and tokenizer on all hosts. Generate each pack locally (the index contains local paths). Verify the shard hashes separately: the v2 hello checks geometry, cuts and adjacent roles and does not authenticate the model or peer. The current loader expects a complete pack. Do not substitute sparse files with missing ranges.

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

The relay owns independent upstream and downstream links. A failed downstream link requires restarting the affected chain and replaying the input. A partial stage cannot take over missing layers. TCP is required even for the loopback test. Chain mode disables CUDA graph replay.

Strict residency rejects partial CPU copies, missing CUDA registrations, helper-owned experts and incompatible storage or migration options. It disables lending VRAM experts to prompt scratch. Check the per-process counts and the CUDA-pinned bytes after load. Apply `MemorySwapMax=0` to each inference unit. This setting alone cannot verify physical residency. The placement algorithm still needs a measured routing profile and a reproducibility check. Separately trace model reads by file and offset after warm-up; only the two Engram tables on the front should need SSD reads.

## Moving layer 14 to the relay

If the front is short of host memory, try `MAYA_DS4_CHAIN=14,29` on all three hosts, with `--part-from 14` on the relay and `--part-from 29` on the tail. This assigns layer 14 to the relay. To keep its random SSD reads on the front, run `python3 tools/ds4/serve_engram.py --pack /path/to/front/pack --port 28394` there, then forward a separate port from the relay with `ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:28394:127.0.0.1:28394 relay` from the front. Verify the reverse listener is loopback-only and set `MAYA_DS4_EG_REMOTE_PORT=28394` **on the relay only**. Start with `DS4_ENGRAM_THREADS=8` there. Do not enable `DS4_ENGRAM_RAM`.

The experimental reader supports the 1214 Q5_K layer-14 table with 256 values per row. Each reader has one connection and requests up to 512 noncontiguous rows by absolute shard offset. The server confines reads to aligned 176-byte rows inside this table. The protocol assumes the same verified files, little-endian hosts, private loopback and trusted local users. A failed remote read ends the relay. Record traffic on both SSH tunnels when comparing the splits.

## Regression and updates

In a build configured with `MAYA_BUILD_TESTS=ON`:

```sh
cmake --build "$build" --target ds4_pool_test ds4_chain_test ds4_strict_resident_test ds4_engram_reader_test ds4_engram_remote_test
ctest --test-dir "$build" -R '^ds4_(pool|chain|strict_resident|engram_reader|engram_remote)_test$' --output-on-failure
python3 tools/check_hip_compat.py
```

`ds4_chain_test` compiles the engine's pool implementation against synthetic device operations. Two TCP links exercise the handshake, chunk and window traffic, layer-dependent KV and activations, sampling, control messages, checkpoint/restore, reset, mismatched cuts and downstream failure. The strict tests exercise the decision rules without allocating real GPU memory.

For each upstream release, fetch `upstream`, record the candidate commit, then merge it into a disposable branch based on `ds4-lan`. Review every change to pool framing, layer selection, memory placement and pinning. Repeat the tests above, rebuild `maya-ds4` with CUDA, and smoke-test single-host and legacy two-host modes with both flags unset. Compare fixed-input greedy token IDs against a reference run using the same quantization and arithmetic. Test interruption, restore and loss of each link. Keep the previous binary and revision until these checks pass.

For each stage record peak RAM/VRAM, locked bytes, swap, model file reads, prompt tokens/s and generated tokens/s at 262144, 524288 and 1048576 context, advancing only after the previous level passes. `MAYA_MIXED_TRACE=1` prints per-stage wall times, payload bytes and waits. Relay times may include waiting for downstream replies. Intervals overlap; measure end-to-end latency at the front. `DS4_POOL_PROF=1` adds synchronization and is for diagnosis only.
