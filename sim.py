"""LIBERO-Goal in simulation: one worker process per environment, batched policy calls.

Follows the standard OpenVLA / openpi LIBERO evaluation: the task's fixed initial states, 10 no-op
steps to let objects settle, images flipped to the dataset orientation, state = eef position +
axis-angle + gripper joints, at most 300 steps for LIBERO-Goal, success = the task's goal predicate.
"""

import math
import multiprocessing as mp
import os

import numpy as np

MAX_STEPS = 300
WAIT = 10
NOOP = [0.0] * 6 + [-1.0]


def quat2axisangle(q):
    q = np.array(q, dtype=np.float64)
    q[3] = min(max(q[3], -1.0), 1.0)
    den = math.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * math.acos(q[3]) / den


def obs_of(o):
    return dict(agent=np.ascontiguousarray(o["agentview_image"][::-1, ::-1]),
                wrist=np.ascontiguousarray(o["robot0_eye_in_hand_image"][::-1, ::-1]),
                state=np.concatenate([o["robot0_eef_pos"], quat2axisangle(o["robot0_eef_quat"]),
                                      o["robot0_gripper_qpos"]]).astype(np.float32))


def suite(name="libero_goal"):
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name]()


def worker(conn, suite_name, gpu_render=True):
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    s = suite(suite_name)
    env, cur = None, None
    while True:
        cmd, arg = conn.recv()
        if cmd == "reset":
            task_id, init_id = arg
            if cur != task_id:
                if env is not None:
                    env.close()
                t = s.get_task(task_id)
                env = OffScreenRenderEnv(
                    bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder,
                                                t.bddl_file),
                    camera_heights=256, camera_widths=256)
                env.seed(0)
                cur = task_id
            env.reset()
            o = env.set_init_state(s.get_task_init_states(task_id)[init_id])
            for _ in range(WAIT):
                o, _, _, _ = env.step(NOOP)
            conn.send(obs_of(o))
        elif cmd == "step":
            o, r, done, info = env.step(list(arg))
            conn.send((obs_of(o), bool(done)))
        elif cmd == "close":
            if env is not None:
                env.close()
            conn.close()
            return


class Pool:
    def __init__(self, n, suite_name="libero_goal"):
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for _ in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, suite_name), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def reset(self, jobs):
        for c, j in zip(self.conns, jobs):
            c.send(("reset", j))
        return [c.recv() for c in self.conns[: len(jobs)]]

    def step(self, idx, actions):
        for i, a in zip(idx, actions):
            self.conns[i].send(("step", a))
        return [self.conns[i].recv() for i in idx]

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for p in self.procs:
            p.join(5)


def run(policy, jobs, n_envs=16, replan=8, record=False, log=print):
    """Run episodes; jobs = [(task_id, init_id)]. policy.plan(histories, jobs) -> action chunks.

    Every `replan` steps each environment asks for a new chunk and executes its first `replan`
    actions. Returns one dict per job: success, steps (and the front-camera frames if record).
    """
    pool = Pool(min(n_envs, len(jobs)))
    results = [None] * len(jobs)
    todo = list(range(len(jobs)))
    try:
        while todo:
            batch, todo = todo[: len(pool.conns)], todo[len(pool.conns):]
            obs = pool.reset([jobs[j] for j in batch])
            hist = [[o] for o in obs]
            queue = [[] for _ in batch]
            active = list(range(len(batch)))
            steps = [0] * len(batch)
            done = [False] * len(batch)
            while active:
                need = [i for i in active if not queue[i]]
                if need:
                    chunks = policy.plan([hist[i] for i in need], [jobs[batch[i]] for i in need])
                    for i, c in zip(need, chunks):
                        queue[i] = list(c[:replan])
                acts = [queue[i].pop(0) for i in active]
                outs = pool.step(active, acts)
                still = []
                for i, (o, d) in zip(active, outs):
                    hist[i].append(o)
                    if not record and len(hist[i]) > 32:
                        hist[i] = hist[i][-32:]
                    steps[i] += 1
                    if d:
                        done[i] = True
                    if not d and steps[i] < MAX_STEPS:
                        still.append(i)
                    else:
                        queue[i] = []
                active = still
            for i, j in enumerate(batch):
                results[j] = dict(task_id=jobs[j][0], init_id=jobs[j][1], success=done[i],
                                  steps=steps[i])
                if record:
                    results[j]["frames"] = np.stack([h["agent"] for h in hist[i]])
            log(f"{sum(r is not None for r in results)}/{len(jobs)} done, "
                f"success so far {np.mean([r['success'] for r in results if r]):.3f}")
    finally:
        pool.close()
    return results
