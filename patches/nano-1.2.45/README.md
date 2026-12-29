# Nano 1.2.45: private Chat prefill

Apply `prefill.patch` to a **fresh, writable copy** of the fleet's ported Maya 1.2.45 source, after the `27e1cff` port and the inclusive/DMA patches (`local-ai/bench/home-nano-1228/port.py`). This checkout's root sources are older. The patch contains the frontend, engine and offline tests. The frontend and rebuilt `maya-nemochonk` travel together.

From this directory, set `MAYA_SRC` to that fresh copy. CPU checks require CMake, Ninja, a C++17 compiler and the Maya Python test dependencies. The existing frontend regression suite starts a temporary loopback fixture with a mock engine; run just `serve.test_explify_prefill` for in-memory HTTP checks.

```sh
set -eu
patch=$PWD/prefill.patch
cd "${MAYA_SRC:?set MAYA_SRC to the disposable copy}"
test "$(cat VERSION)" = 1.2.45
git apply --check --whitespace=error-all "$patch"
git apply --whitespace=error-all "$patch"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export TMPDIR=$tmp
cmake -S tests/nemochonk -B "$tmp/cpu" -G Ninja -DCMAKE_BUILD_TYPE=Debug -DNC_VERSION=1.2.45
cmake --build "$tmp/cpu" --target nc_test_robust nc_test_vision_prefix -j4
timeout 20 "$tmp/cpu/nc_test_robust"
timeout 10 "$tmp/cpu/nc_test_vision_prefix"
timeout 40 python3 -B -m unittest serve.test_explify_prefill serve.test_nemochonk_frontend serve.test_nemochonk_vision
```

## Manager contract

- Check **`GET /status` → `explify_prefill: true`** (JSON boolean) on the admitted instance before sending. Missing capability means skip. Old frontends ignore unknown JSON fields and could generate a token. Only the API-only, loopback, single-slot Nano with reuse enabled and the current child's `READY ... stop ... explify_prefill=1` advertises support.
- Keep Maya private. Reject client-supplied `explify_prefill` at public ingress. Use the existing loopback `Bearer local` convention or the configured Maya API key through Angelina's private bridge. Loopback plus `local` does not distinguish other local processes.
- Send the normal `POST /v1/chat/completions` payload, including tools, images, reasoning and the usual `ablate` selection. Set `explify_prefill: true`, `stream: true`, `max_tokens: 1`, `stream_options.include_usage: true`. Omit `max_completion_tokens`, `strata_resume` and `strata_mcp`.
- Require HTTP 200, `X-Explify-Prefill: 1`, a text-free Chat stream ending with `finish_reason: "stop"`, prompt usage, zero completion tokens and `[DONE]`. Reject errors and incomplete streams. The header acknowledges mode selection; only the final usage confirms native completion.
- Close the stream to cancel. The client watcher and silent-engine checks each run at 0.5 s intervals. The frontend retains the FIFO while sending `STOP` and draining through `DONE`. Native cancellation is cooperative at the existing vision and prompt chunk boundaries. Wait for normal admission/drain checks before reusing the instance.

`GEN PREFILL` and `GENI PREFILL` use a nonnumeric limit that older binaries reject. The native path commits prompt KV and restore points, requests no output logits and skips the sampler and speculative decoder. Success requires a fresh `DONE 0 <prompt> <ms> 0.0 prefill ...`. A longer matching prompt can reuse the full prefix; an identical follow-up normally restores at length minus one to compute its first logits. Steering changes use the fleet's separate cache histories. The new tests use an in-memory HTTP handler, simulated child process and CPU mock backend; GPU placement, live shared vision and latency need separate acceptance.
