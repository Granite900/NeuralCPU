import time
import numpy as np
import torch
from chip8 import Chip8
import neural_cpu as N


@torch.no_grad()
def parallel_replay(model, rom, traces, cap, code_pcs, heartbeat_pc, eat_pc, device,
                    amp=None, timeout=2000, report_every=20_000):
    """Replay several recorded games at once on the neural CPU, next to the real CPU.
    One batched forward pass per instruction serves every game still running.
    Same rules and results as snake_lib.replay, game by game."""
    G = len(traces)
    ref = [Chip8(rom) for _ in range(G)]
    emu = [Chip8(rom) for _ in range(G)]
    res = [dict(first_wrong=None, first_fatal=None, apples=0, steps=0) for _ in range(G)]
    last_beat = [0] * G
    alive = [g for g in range(G) if len(traces[g]["pc"]) > 0]
    n_max = min(cap, max(len(t["pc"]) for t in traces))
    t0 = time.time()
    model.eval()
    for s in range(n_max):
        alive = [g for g in alive if s < min(cap, len(traces[g]["pc"]))]
        if not alive:
            break
        xs, buses, inputs = [], [], []
        for g in alive:
            tr = traces[g]
            keys, rnd, tick = int(tr["keys"][s]), int(tr["rnd"][s]), bool(tr["tick"][s])
            ref[g].step(keys, rnd, tick)
            x, bus = N.encode(emu[g], keys, rnd, tick)
            xs.append(bytes(x)); buses.append(bus)
        xb = torch.frombuffer(bytearray(b"".join(xs)), dtype=torch.uint8).to(device).view(len(alive), N.N_IN)
        if amp is not None and device != "cpu":
            with torch.autocast("cuda", dtype=amp):
                y = model(xb).argmax(-1)
        else:
            y = model(xb).argmax(-1)
        y = y.to(torch.uint8).cpu().numpy()
        still = []
        for k, g in enumerate(alive):
            e = emu[g]
            N.write_back(e, y[k].tolist(), buses[k])
            r = res[g]
            r["steps"] = s + 1
            if r["first_wrong"] is None and not e.same_as(ref[g]):
                r["first_wrong"] = s + 1
            if e.pc == heartbeat_pc:
                last_beat[g] = s
            if e.pc == eat_pc:
                r["apples"] += 1
            frozen = heartbeat_pc is not None and s - last_beat[g] > timeout
            if e.pc not in code_pcs or e.bad_op or frozen:
                r["first_fatal"] = s + 1
            else:
                still.append(g)
        alive = still
        if report_every and (s + 1) % report_every == 0:
            print(f"  {s + 1:,} instructions, {len(alive)} games still running "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return res
