"""Snake autopilot, trace recording, state reconstruction and the crash-curve harness."""
import os
import numpy as np
from chip8 import Chip8, W, H, PROG_START, op_family

UP, DOWN, LEFT, RIGHT = 2, 8, 4, 6
_MOVES = [(0, 255, UP), (0, 1, DOWN), (255, 0, LEFT), (1, 0, RIGHT)]


def snake_length(emu):
    return (emu.V[8] - emu.V[9]) & 0xFF


def autopilot(emu, rng, eps=0.05, max_len=180):
    """Pick a key from the game state: head toward the food, avoid the body,
    sometimes move at random. Steers into itself once the snake gets long, so the
    8-bit body buffer never overflows and the data contains plenty of deaths."""
    V = emu.V
    hx, hy, dx, dy, fx, fy = V[2], V[3], V[4], V[5], V[6], V[7]
    opts = []
    for mx, my, key in _MOVES:
        if (dx or dy) and mx == (-dx) & 255 and my == (-dy) & 255:
            continue  # reversing is ignored by the game anyway
        nx, ny = (hx + mx) & 63, (hy + my) & 31
        occupied = bool(emu.disp[ny * W + nx]) and not (nx == fx and ny == fy)
        dist = min((fx - nx) % 64, (nx - fx) % 64) + min((fy - ny) % 32, (ny - fy) % 32)
        opts.append((occupied, dist, key))
    if snake_length(emu) > max_len:
        bad = [o for o in opts if o[0]]
        if bad:
            return 1 << bad[0][2]
    safe = [o for o in opts if not o[0]] or opts
    pick = safe[rng.integers(len(safe))] if rng.random() < eps else min(safe, key=lambda o: o[1])
    return 1 << pick[2]


def pack_screen(disp):
    return np.packbits(np.frombuffer(bytes(disp), dtype=np.uint8))


def record_run(rom, n_instr, seed=0, ipf=12, eps=0.05, snapshot_every=4096, dead_pc=None):
    """Play Snake with the autopilot for n_instr instructions and log everything.

    Per instruction: the state *before* it (registers), the opcode, the inputs
    (keys, random byte, timer tick) and the exact list of changes it made.
    Memory, screen and stack are stored as periodic snapshots plus those changes,
    so any step's full state can be rebuilt exactly (see state_at).
    Per frame: the packed screen, keys and score, for a game-level model later.
    """
    rng = np.random.default_rng(seed)
    emu = Chip8(rom)
    N = n_instr
    pc = np.zeros(N, np.uint16); op = np.zeros(N, np.uint16); keys_a = np.zeros(N, np.uint16)
    rnd_a = np.zeros(N, np.uint8); tick_a = np.zeros(N, np.uint8); Vs = np.zeros((N, 16), np.uint8)
    I = np.zeros(N, np.uint16); sp = np.zeros(N, np.uint8); dt = np.zeros(N, np.uint8)
    st = np.zeros(N, np.uint8)
    d_off = np.zeros(N + 1, np.int64); d_kind, d_idx, d_val = [], [], []
    snaps_step, snaps_mem, snaps_disp, snaps_stack = [], [], [], []
    f_disp, f_keys, f_score, f_step = [], [], [], []
    deaths = 0
    keys = 0
    rand = rng.integers(0, 256, size=N, dtype=np.uint8)
    for s in range(N):
        if s % ipf == 0:
            keys = autopilot(emu, rng, eps)
            f_disp.append(pack_screen(emu.disp)); f_keys.append(keys)
            f_score.append(emu.V[0xD]); f_step.append(s)
        if s % snapshot_every == 0:
            snaps_step.append(s); snaps_mem.append(bytes(emu.mem))
            snaps_disp.append(bytes(emu.disp)); snaps_stack.append(list(emu.stack))
        if dead_pc is not None and emu.pc == dead_pc:
            deaths += 1
        pc[s] = emu.pc; op[s] = emu.opcode(); keys_a[s] = keys
        rnd_a[s] = rand[s]; tick = (s % ipf) == ipf - 1; tick_a[s] = tick
        Vs[s] = np.frombuffer(bytes(emu.V), np.uint8)
        I[s] = emu.I; sp[s] = emu.sp; dt[s] = emu.dt; st[s] = emu.st
        ch = emu.step(keys, int(rand[s]), tick)
        for k, i, v in ch:
            d_kind.append(k); d_idx.append(i); d_val.append(v)
        d_off[s + 1] = len(d_kind)
    return dict(
        pc=pc, op=op, keys=keys_a, rnd=rnd_a, tick=tick_a, V=Vs, I=I, sp=sp, dt=dt, st=st,
        diff_off=d_off, diff_kind=np.array(d_kind, np.uint8), diff_idx=np.array(d_idx, np.uint16),
        diff_val=np.array(d_val, np.uint16),
        snap_step=np.array(snaps_step, np.int64),
        snap_mem=np.frombuffer(b"".join(snaps_mem), np.uint8).reshape(-1, 4096),
        snap_disp=np.frombuffer(b"".join(snaps_disp), np.uint8).reshape(-1, W * H),
        snap_stack=np.array(snaps_stack, np.uint16),
        frame_disp=np.array(f_disp, np.uint8), frame_keys=np.array(f_keys, np.uint16),
        frame_score=np.array(f_score, np.uint8), frame_step=np.array(f_step, np.int64),
        deaths=np.array(deaths), ipf=np.array(ipf), seed=np.array(seed),
    )


def changes_at(tr, s):
    a, b = tr["diff_off"][s], tr["diff_off"][s + 1]
    return list(zip(tr["diff_kind"][a:b].tolist(), tr["diff_idx"][a:b].tolist(),
                    tr["diff_val"][a:b].tolist()))


def state_at(tr, s, rom=b""):
    """Rebuild the exact machine state just before instruction s of a recorded run."""
    k = int(np.searchsorted(tr["snap_step"], s, side="right") - 1)
    s0 = int(tr["snap_step"][k])
    emu = Chip8(rom)
    emu.mem[:] = tr["snap_mem"][k].tobytes()
    emu.disp[:] = tr["snap_disp"][k].tobytes()
    emu.stack = [int(v) for v in tr["snap_stack"][k]]
    for t in range(s0, s):
        emu.apply(changes_at(tr, t))
    emu.V[:] = tr["V"][s].tobytes()
    emu.I, emu.pc, emu.sp = int(tr["I"][s]), int(tr["pc"][s]), int(tr["sp"][s])
    emu.dt, emu.st = int(tr["dt"][s]), int(tr["st"][s])
    return emu


def save_run(path, tr):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **tr)
    os.replace(tmp, path)


def load_run(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- crash-curve harness

def replay(rom, tr, stepper, max_steps, code_pcs, heartbeat_pc=None, eat_pc=None, timeout=2000):
    """Run a candidate CPU (stepper) on the recorded inputs next to the real one.

    stepper(emu, keys, rnd, tick) must advance emu by one instruction in place.
    Returns first_wrong (first step where any bit differs from the real CPU) and
    first_fatal: the first step where the program counter leaves the program's code, or,
    if heartbeat_pc is given, where the game's main loop hasn't run for `timeout`
    instructions (a frozen game). apples counts visits to eat_pc before the crash.
    """
    ref, emu = Chip8(rom), Chip8(rom)
    first_wrong = first_fatal = None
    apples, last_beat = 0, 0
    n = min(max_steps, len(tr["pc"]))
    for s in range(n):
        keys, rnd, tick = int(tr["keys"][s]), int(tr["rnd"][s]), bool(tr["tick"][s])
        ref.step(keys, rnd, tick)
        stepper(emu, keys, rnd, tick)
        if first_wrong is None and not emu.same_as(ref):
            first_wrong = s + 1
        if emu.pc == heartbeat_pc:
            last_beat = s
        if emu.pc == eat_pc:
            apples += 1
        frozen = heartbeat_pc is not None and s - last_beat > timeout
        if emu.pc not in code_pcs or emu.bad_op or frozen:
            first_fatal = s + 1
            break
    return dict(first_wrong=first_wrong, first_fatal=first_fatal, apples=apples, steps=s + 1)


def noisy_cpu(p, rng):
    """The real CPU, but with probability p per instruction one of the values it writes
    has a random bit flipped: a stand-in for a neural CPU that is right (1 - p) of the time."""
    def stepper(emu, keys, rnd, tick):
        ch = emu.step(keys, rnd, tick)
        if rng.random() < p:
            kind, idx, val = ch[rng.integers(len(ch))]
            width = {0: 8, 1: 12, 2: 12, 3: 4, 4: 12, 5: 8, 6: 8, 7: 8, 8: 1}[kind]
            emu.apply([(kind, idx, val ^ (1 << int(rng.integers(width))))])
    return stepper


def family_counts(tr):
    fams = {}
    ops, counts = np.unique(tr["op"], return_counts=True)
    for o, c in zip(ops.tolist(), counts.tolist()):
        f = op_family(o)
        fams[f] = fams.get(f, 0) + c
    return fams


# ---------------------------------------------------------------- dataset + visuals

def gen_one(args):
    """Worker for parallel generation: (rom, n_instr, seed, path, dead_pc) -> summary.
    Skips runs that already exist, so generation can resume after a disconnect."""
    rom, n_instr, seed, path, dead_pc = args
    if not os.path.exists(path):
        save_run(path, record_run(rom, n_instr, seed=seed, dead_pc=dead_pc))
    tr = load_run(path)
    sc = tr["frame_score"].astype(int)
    games = np.split(sc, np.where(np.diff(sc) < 0)[0] + 1)
    return dict(seed=seed, instr=len(tr["pc"]), deaths=int(tr["deaths"]),
                apples=[int(g.max()) for g in games[:-1]], bytes=os.path.getsize(path))


def frames_to_gif(frame_disp, path, scale=8, every=2, max_frames=900, fps=30):
    """Render packed screens to an animated GIF (snake in light green on dark green)."""
    from PIL import Image
    pal = np.array([[18, 38, 28], [170, 230, 140]], np.uint8)
    imgs = []
    for f in frame_disp[::every][:max_frames]:
        px = np.unpackbits(f)[: W * H].reshape(H, W)
        rgb = pal[px].repeat(scale, 0).repeat(scale, 1)
        imgs.append(Image.fromarray(rgb))
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps) * every,
                 loop=0, optimize=False)
    return path


def live_play(rom, stepper, code_pcs, max_frames=3600, seed=0, ipf=12, eps=0.05,
              heartbeat_pc=None, eat_pc=None, timeout=2000):
    """Let the autopilot play Snake on any CPU (real or neural), reacting to what that CPU
    actually shows. Stops at a crash: the program counter leaves the program, or the main
    loop (heartbeat_pc) stops running. Apples are counted when eat_pc executes."""
    rng = np.random.default_rng(seed)
    emu = Chip8(rom)
    frames, apples, steps, last_beat = [], 0, 0, 0
    for f in range(max_frames):
        keys = autopilot(emu, rng, eps)
        frames.append(pack_screen(emu.disp))
        for k in range(ipf):
            stepper(emu, keys, int(rng.integers(256)), k == ipf - 1)
            steps += 1
            if emu.pc == heartbeat_pc:
                last_beat = steps
            if emu.pc == eat_pc:
                apples += 1
            frozen = heartbeat_pc is not None and steps - last_beat > timeout
            if emu.pc not in code_pcs or emu.bad_op or frozen:
                frames.append(pack_screen(emu.disp))
                return dict(frames=np.array(frames), apples=apples, steps=steps, crashed=True)
    return dict(frames=np.array(frames), apples=apples, steps=steps, crashed=False)
