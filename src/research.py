"""Part 3: finishing experiments and the interactive demo's engine."""
import time
import numpy as np
import torch
from chip8 import Chip8, W, H, op_family, disassemble
import neural_cpu as N
import snake_lib as S


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    cfg = ck["config"]
    m = N.NeuralCPU(cfg["d"], cfg["layers"], cfg["heads"]).to(device).eval()
    m.load_state_dict(ck["model"])
    return m, ck["step"]


def _forward(model, xb, device, amp):
    if amp is not None and device != "cpu":
        with torch.autocast("cuda", dtype=amp):
            return model(xb).float()
    return model(xb).float()


def _margins(logits):
    """For each example: the smallest winner-minus-runner-up gap over its 43 output bytes,
    and which output byte that was."""
    top2 = logits.topk(2, -1).values
    gap = top2[..., 0] - top2[..., 1]
    m, slot = gap.min(-1)
    return m.cpu().numpy(), slot.cpu().numpy()


def diff_count(a, b):
    """How many values differ between two machines (registers, pointers, timers, stack,
    memory bytes and screen pixels)."""
    n = sum(x != y for x, y in zip(a.V, b.V))
    n += (a.I != b.I) + (a.pc != b.pc) + (a.sp != b.sp) + (a.dt != b.dt) + (a.st != b.st)
    n += sum(x != y for x, y in zip(a.stack, b.stack))
    if a.mem != b.mem:
        n += sum(x != y for x, y in zip(a.mem, b.mem))
    if a.disp != b.disp:
        n += sum(x != y for x, y in zip(a.disp, b.disp))
    return int(n)


# ---------------------------------------------------------------- experiment: stress test

@torch.no_grad()
def parallel_live(model, rom, code_pcs, heartbeat_pc, eat_pc, device, amp, eps_list, seeds,
                  max_frames=7200, ipf=12, timeout=2000, report_every=1200):
    """Fresh games where the autopilot reacts to the NEURAL CPU's own screen, several at once.
    A real CPU twin gets the same keys and random numbers, so we still know the first wrong bit.
    eps = how often the autopilot moves at random (more random = stranger game states).
    Returns one result per (eps, seed): first_wrong, first_fatal (instructions), apples, frames."""
    games = [(e, s) for e in eps_list for s in seeds]
    G = len(games)
    emu = [Chip8(rom) for _ in range(G)]
    ref = [Chip8(rom) for _ in range(G)]
    rng = [np.random.default_rng(10_000 + 97 * g) for g in range(G)]
    res = [dict(eps=e, seed=s, first_wrong=None, first_fatal=None, apples=0, frames=0)
           for e, s in games]
    last_beat = [0] * G
    alive = list(range(G))
    step = 0
    t0 = time.time()
    model.eval()
    for f in range(max_frames):
        if not alive:
            break
        keys = {g: S.autopilot(emu[g], rng[g], res[g]["eps"]) for g in alive}
        for k in range(ipf):
            tick = k == ipf - 1
            xs, buses, rnds = [], [], []
            for g in alive:
                r = int(rng[g].integers(256))
                rnds.append(r)
                ref[g].step(keys[g], r, tick)
                x, bus = N.encode(emu[g], keys[g], r, tick)
                xs.append(bytes(x)); buses.append(bus)
            xb = torch.frombuffer(bytearray(b"".join(xs)), dtype=torch.uint8).to(device).view(len(alive), N.N_IN)
            y = _forward(model, xb, device, amp).argmax(-1).to(torch.uint8).cpu().numpy()
            still = []
            for j, g in enumerate(alive):
                e, r = emu[g], res[g]
                N.write_back(e, y[j].tolist(), buses[j])
                if r["first_wrong"] is None and not e.same_as(ref[g]):
                    r["first_wrong"] = step + 1
                if e.pc == heartbeat_pc:
                    last_beat[g] = step
                if e.pc == eat_pc:
                    r["apples"] += 1
                if e.pc not in code_pcs or e.bad_op or step - last_beat[g] > timeout:
                    r["first_fatal"] = step + 1
                else:
                    still.append(g)
            alive = still
            step += 1
        for g in alive:
            res[g]["frames"] = f + 1
        if report_every and (f + 1) % report_every == 0:
            print(f"  {(f + 1) / 60:.0f} s of play, {len(alive)}/{G} games still running "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return res


# ---------------------------------------------------------------- experiment: confidence map

@torch.no_grad()
def parallel_margins(model, rom, traces, cap, device, amp, report_every=20_000):
    """Replay recorded games on the neural CPU and record, at every instruction, how sure it was
    (its smallest winner-minus-runner-up gap over the 43 output bytes) and on which output byte.
    Returns a dict of arrays: margin, slot, pc, op, game, step."""
    G = len(traces)
    emu = [Chip8(rom) for _ in range(G)]
    out = {k: [] for k in ("margin", "slot", "pc", "op", "game", "step")}
    n_max = min(cap, max(len(t["pc"]) for t in traces))
    t0 = time.time()
    for s in range(n_max):
        games = [g for g in range(G) if s < min(cap, len(traces[g]["pc"]))]
        xs, buses, pcs, ops = [], [], [], []
        for g in games:
            tr = traces[g]
            x, bus = N.encode(emu[g], int(tr["keys"][s]), int(tr["rnd"][s]), bool(tr["tick"][s]))
            xs.append(bytes(x)); buses.append(bus); pcs.append(emu[g].pc); ops.append(emu[g].opcode())
        xb = torch.frombuffer(bytearray(b"".join(xs)), dtype=torch.uint8).to(device).view(len(games), N.N_IN)
        logits = _forward(model, xb, device, amp)
        m, slot = _margins(logits)
        y = logits.argmax(-1).to(torch.uint8).cpu().numpy()
        for j, g in enumerate(games):
            N.write_back(emu[g], y[j].tolist(), buses[j])
        out["margin"].append(m); out["slot"].append(slot)
        out["pc"].append(np.array(pcs)); out["op"].append(np.array(ops))
        out["game"].append(np.array(games)); out["step"].append(np.full(len(games), s))
        if report_every and (s + 1) % report_every == 0:
            print(f"  {s + 1:,} instructions per game ({time.time() - t0:.0f}s)", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def margin_table(mg, low_pct=1.0):
    """Per instruction type: share of instructions, median margin, the low tail
    (low_pct percentile) and the minimum. Sorted from least to most confident."""
    fam = np.array([op_family(int(o)) for o in mg["op"]])
    rows = []
    for f in sorted(set(fam)):
        m = mg["margin"][fam == f]
        rows.append(dict(instruction=f, share=len(m) / len(fam), median=float(np.median(m)),
                         low=float(np.percentile(m, low_pct)), minimum=float(m.min())))
    return sorted(rows, key=lambda r: r["low"])


# ---------------------------------------------------------------- the interactive demo's engine

class DemoMachine:
    """One playable Snake on the neural CPU, with a real CPU twin fed the same inputs.
    step_frame(keys) runs one 60 Hz frame (12 instructions) and returns what the page shows."""

    def __init__(self, model, rom, labels, code_pcs, device, amp, ipf=12, seed=0):
        self.model, self.rom, self.device, self.amp, self.ipf = model, rom, device, amp, ipf
        self.labels, self.code_pcs = labels, code_pcs
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, driver=None):
        self.emu, self.ref = Chip8(self.rom), Chip8(self.rom)
        self.driver = driver or getattr(self, "driver", "neural")
        self.steps = self.apples = self.frames = 0
        self.first_wrong = None
        self.crashed = False
        self.last_beat = 0
        self.t_total = 0.0

    @torch.no_grad()
    def _neural_step(self, keys, rnd, tick):
        x, bus = N.encode(self.emu, keys, rnd, tick)
        xb = torch.frombuffer(bytearray(x), dtype=torch.uint8).to(self.device).unsqueeze(0)
        logits = _forward(self.model, xb, self.device, self.amp)
        m, slot = _margins(logits)
        N.write_back(self.emu, logits.argmax(-1)[0].to(torch.uint8).cpu().tolist(), bus)
        return float(m[0]), int(slot[0])

    def step_frame(self, keys):
        t0 = time.time()
        low, low_slot, low_op = 99.0, 0, 0
        trace = []
        for k in range(self.ipf):
            if self.crashed:
                break
            tick = k == self.ipf - 1
            rnd = int(self.rng.integers(256))
            pc, op = self.emu.pc, self.emu.opcode()
            self.ref.step(keys, rnd, tick)
            if self.driver == "neural":
                m, slot = self._neural_step(keys, rnd, tick)
            else:
                self.emu.step(keys, rnd, tick)
                m, slot = 99.0, 0
            trace.append(f"{pc:03X}  {disassemble(op)}")
            if m < low:
                low, low_slot, low_op = m, slot, op
            self.steps += 1
            if self.first_wrong is None and not self.emu.same_as(self.ref):
                self.first_wrong = self.steps
            if self.emu.pc == self.labels["loop"]:
                self.last_beat = self.steps
            if self.emu.pc == self.labels["eat"]:
                self.apples += 1
            if (self.emu.pc not in self.code_pcs or self.emu.bad_op
                    or self.steps - self.last_beat > 2000):
                self.crashed = True
        self.frames += 1
        self.t_total += time.time() - t0
        e = self.emu
        return dict(
            screen=np.packbits(np.frombuffer(bytes(e.disp), np.uint8)).tobytes().hex(),
            V=list(e.V), I=e.I, PC=e.pc, SP=e.sp, DT=e.dt,
            trace=trace[-6:], margin=round(low, 2) if low < 99 else None,
            margin_op=disassemble(low_op) if low < 99 else "",
            margin_out=N.OUT_NAMES[low_slot] if low < 99 else "",
            differs=diff_count(e, self.ref), first_wrong=self.first_wrong,
            steps=self.steps, apples=self.apples, crashed=self.crashed, driver=self.driver,
            ips=round(self.steps / self.t_total) if self.t_total else 0,
        )
