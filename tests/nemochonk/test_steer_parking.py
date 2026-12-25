#!/usr/bin/env python3
"""CPU regression for steering-keyed RAM parking in the single NemoChonk slot.

The tiny model makes the cache observable: a resumed turn must reuse the whole
previous history and produce the same greedy tokens as an uninterrupted run.
The ablated and plain requests deliberately use identical token IDs.
"""
from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "nemochonk"))
import ablate_fit as AF  # noqa: E402
import make_tiny_gguf  # noqa: E402

_spec = importlib.util.spec_from_file_location("nc_test_slot_keep", pathlib.Path(__file__).with_name("test_slot_keep.py"))
_slot_keep = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(_slot_keep)
ServeClient = _slot_keep.ServeClient


class KeyedClient(ServeClient):
    def gen_key(self, ids: list[int], max_new: int = 4, ablate: bool = False,
                cold: bool = False) -> tuple[list[int], int]:
        assert self.p.stdin is not None and self.p.stdout is not None
        keys = f"ablate={int(ablate)} logit_bias=0:-inf " + ("cold=1 " if cold else "")
        self.p.stdin.write(f"GEN {max_new} temperature=0 {keys}{','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks: list[int] = []
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError(f"maya-nemochonk EOF during GEN:\n{self._collect_stderr()}")
            fields = out.split()
            if fields[0] == "T":
                toks.append(int(fields[1]))
            elif fields[0] == "ERR":
                raise RuntimeError(f"serve returned {out.strip()}")
            elif fields[0] == "DONE":
                return toks, int(fields[8])

    def gen_stop(self, ids: list[int], max_new: int, ablate: bool = False,
                 after: int = 1) -> tuple[list[int], int, str]:
        """Generate a few tokens, stop the single request, and return its DONE fields."""
        assert self.p.stdin is not None and self.p.stdout is not None
        keys = f"ablate={int(ablate)} logit_bias=0:-inf "
        self.p.stdin.write(f"GEN {max_new} temperature=0 {keys}{','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        toks: list[int] = []
        while len(toks) < after:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError(f"maya-nemochonk EOF before cancellation:\n{self._collect_stderr()}")
            fields = out.split()
            if fields[0] == "T":
                toks.append(int(fields[1]))
            elif fields[0] in ("ERR", "DONE"):
                raise RuntimeError(f"request ended before cancellation: {out.strip()}")
        self.p.stdin.write("STOP\n")
        self.p.stdin.flush()
        while True:
            out = self.p.stdout.readline()
            if not out:
                raise RuntimeError(f"maya-nemochonk EOF during cancellation:\n{self._collect_stderr()}")
            fields = out.split()
            if fields[0] == "T":
                toks.append(int(fields[1]))
            elif fields[0] == "ERR":
                raise RuntimeError(f"serve returned {out.strip()}")
            elif fields[0] == "DONE":
                return toks, int(fields[8]), fields[5]


def client(exe: str, gguf: pathlib.Path, direction: pathlib.Path, env: dict[str, str],
           max_ctx: int = 256) -> KeyedClient:
    return KeyedClient(
        exe, gguf, "cpu", "f32", "off",
        # Token 0 is the sole end ID and every request bans it, so STOP is the cancellation under test.
        ["--eos", "0", "--ablate", str(direction), "--ablate-default", "off"], env,
        max_ctx=max_ctx, parallel=1,
    )


def parking_env(cap: int = 1) -> dict[str, str]:
    return {
        "MAYA_NC_SLOT_KEEP": "1",
        "MAYA_NC_SLOT_CAP": str(cap),
        "MAYA_NC_SLOT_MIN": "1",
        "MAYA_NC_SLOT_MIB": "0",
        "MAYA_NC_SLOT_FILE": "off",
        "MAYA_NC_SLOT_POINTS": "0",
    }


def reference_client(exe: str, gguf: pathlib.Path, direction: pathlib.Path) -> KeyedClient:
    return client(exe, gguf, direction, {
        "MAYA_NC_SLOT_KEEP": "0",
        "MAYA_NC_SLOT_FILE": "off",
    })


def run_alternation(exe: str, gguf: pathlib.Path, direction: pathlib.Path) -> None:
    prompt = [1 + ((i * 5 + 2) % 29) for i in range(12)]
    delta_a = [2, 7, 13]
    delta_b = [4, 11, 18]

    # Uninterrupted references establish both the expected tokens and the
    # normal final-generated-token cache invariant.
    ref = reference_client(exe, gguf, direction)
    try:
        a1_ref, r = ref.gen_key(prompt, ablate=False)
        assert r == 0
        hist_a = prompt + a1_ref
        a2_ref, r = ref.gen_key(hist_a + delta_a, ablate=False)
        assert r == len(hist_a) - 1
    finally:
        ref.quit_and_read_stderr()

    ref = reference_client(exe, gguf, direction)
    try:
        b1_ref, r = ref.gen_key(prompt, ablate=True)
        assert r == 0
        hist_b = prompt + b1_ref
        b2_ref, r = ref.gen_key(hist_b + delta_b, ablate=True)
        assert r == len(hist_b) - 1
    finally:
        ref.quit_and_read_stderr()

    assert a1_ref != b1_ref, "the tiny ablation must change the greedy reference answer"

    # CAP=1 is intentional: restoring A must remove A from the kept list before
    # parking B, otherwise the eviction order can discard the requested state.
    parked = client(exe, gguf, direction, parking_env(cap=1))
    try:
        a1, r = parked.gen_key(prompt, ablate=False)
        assert r == 0 and a1 == a1_ref
        b1, r = parked.gen_key(prompt, ablate=True)
        assert r == 0 and b1 == b1_ref, "ablated request reused the plain KV state"
        a2, r = parked.gen_key(prompt + a1 + delta_a, ablate=False)
        assert r == len(prompt + a1) - 1 and a2 == a2_ref, "plain resume did not use its parked KV"
        b2, r = parked.gen_key(prompt + b1 + delta_b, ablate=True)
        assert r == len(prompt + b1) - 1 and b2 == b2_ref, "ablated resume did not use its parked KV"
    finally:
        parked.quit_and_read_stderr()


def run_cancel(exe: str, gguf: pathlib.Path, direction: pathlib.Path) -> None:
    prompt = [1 + ((i * 7 + 3) % 29) for i in range(10)]
    delta = [5, 12, 21]
    parked = client(exe, gguf, direction, parking_env(cap=2), max_ctx=1024)
    ref = reference_client(exe, gguf, direction)
    try:
        cancelled, _, finish = parked.gen_stop(prompt, max_new=500, ablate=False, after=1)
        assert "cancel" in finish and 0 < len(cancelled) < 500, finish

        # The last emitted token is still pending in the decode loop. Everything
        # before it is a valid cached prefix after STOP/settle.
        ids = prompt + cancelled + delta
        expected, _ = ref.gen_key(ids, ablate=False, cold=True)
        got, reused = parked.gen_key(ids, ablate=False)
        assert reused == len(prompt + cancelled) - 1, "cancelled prefix was not reused"
        assert got == expected, "cancelled KV state changed the continuation"

        # Identical IDs under the other key must start cold, even immediately
        # after a cancellation and a successful same-key restore.
        expected_ab, _ = ref.gen_key(ids, ablate=True, cold=True)
        got_ab, reused_ab = parked.gen_key(ids, ablate=True)
        assert reused_ab == 0 and got_ab == expected_ab, "cross-steering reuse after cancellation"

        # The ordinary state parked by that switch is still resumable.
        ids3 = ids + got + [8, 15, 22]
        expected3, _ = ref.gen_key(ids3, ablate=False, cold=True)
        got3, reused3 = parked.gen_key(ids3, ablate=False)
        assert reused3 == len(ids + got) - 1 and got3 == expected3, "post-cancel resume failed"
    finally:
        ref.quit_and_read_stderr()
        parked.quit_and_read_stderr()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, help="Path to maya-nemochonk executable")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="nc_steer_parking_") as tmp:
        td = pathlib.Path(tmp)
        gguf = td / "tiny.gguf"
        make_tiny_gguf.write_tiny_gguf(gguf, seed=0, mtp=False)
        dim = AF.model_dim(gguf)
        rng = np.random.default_rng(42)
        direction = AF.write_direction(td / "direction.gguf", rng.standard_normal(dim).astype(np.float32),
                                       "NemoChonk-Tiny", "test", 2, scale=1.5)
        run_alternation(args.engine, gguf, direction)
        run_cancel(args.engine, gguf, direction)
    print("test_steer_parking (cpu): ALL PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
