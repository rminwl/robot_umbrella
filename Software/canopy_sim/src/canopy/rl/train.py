"""PPO 학습 (random 모드 날씨). CPU 전용.

사용:
  python -m canopy.rl.train --timesteps 20000 --out outputs/rl/speedtest     # 속도 측정
  python -m canopy.rl.train --out outputs/rl/run1                            # 본 학습 (config/rl.yaml total_timesteps)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..config import PROJECT_ROOT, load_yaml


def make_env(rank: int, seed: int, profile: str | None = None):
    def _f():
        from .env import CanopyEnv, load_rl_cfg
        env = CanopyEnv(mode="random", rl_cfg=load_rl_cfg(profile))
        env.reset(seed=seed + rank)
        return env
    return _f


def main(argv=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=None)
    ap.add_argument("--n-envs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--profile", default=None, help="config/rl.yaml profiles 중 하나 (residual, v2)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "rl" / "run1"))
    a = ap.parse_args(argv)
    from .env import load_rl_cfg
    cfg = load_rl_cfg(a.profile)["ppo"]
    n_envs = a.n_envs or cfg["n_envs"]
    total = a.timesteps or cfg["total_timesteps"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.torch_threads)

    venv = VecMonitor(SubprocVecEnv([make_env(i, a.seed * 1000, a.profile) for i in range(n_envs)], start_method="spawn"),
                      info_keywords=())
    model = PPO("MlpPolicy", venv, n_steps=cfg["n_steps"], batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"],
                learning_rate=cfg["learning_rate"], gamma=cfg["gamma"], gae_lambda=cfg["gae_lambda"],
                clip_range=cfg["clip_range"], ent_coef=cfg["ent_coef"],
                policy_kwargs={"net_arch": cfg["net_arch"], "log_std_init": cfg.get("log_std_init", 0.0)}, seed=a.seed, device="cpu", verbose=0)

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.t0 = time.perf_counter(); self.rows = []; self.ep = []
        def _on_step(self):
            for inf in self.locals["infos"]:
                if "episode_metrics" in inf:
                    self.ep.append(inf["episode_metrics"])
            return True
        def _on_rollout_end(self):
            el = time.perf_counter() - self.t0
            ep = self.ep[-60:]
            row = {"timesteps": self.num_timesteps, "elapsed_s": round(el, 1), "sps": round(self.num_timesteps / el, 1),
                   "episodes": len(self.ep),
                   "ret": round(float(np.mean([e["return"] for e in ep])), 2) if ep else None,
                   "tip": round(float(np.mean([e["tipped"] for e in ep])), 3) if ep else None,
                   "rain_blocked": round(float(np.mean([e["rain_blocked"] for e in ep if e["rain_blocked"] is not None] or [np.nan])), 3),
                   "sun_blocked": round(float(np.mean([e["sun_blocked"] for e in ep if e["sun_blocked"] is not None] or [np.nan])), 3)}
            self.rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            (out / "progress.jsonl").write_text("\n".join(json.dumps(r) for r in self.rows), encoding="utf-8")

    log = Log()
    ck = CheckpointCallback(save_freq=max(1, 200_000 // n_envs), save_path=str(out / "checkpoints"), name_prefix="ppo")
    t0 = time.perf_counter()
    model.learn(total_timesteps=total, callback=[log, ck])
    wall = time.perf_counter() - t0
    model.save(out / "model.zip")
    info = {"timesteps": model.num_timesteps, "wall_s": round(wall, 1), "sps": round(model.num_timesteps / wall, 1),
            "n_envs": n_envs, "torch_threads": a.torch_threads, "profile": a.profile, "cpu_count": __import__("os").cpu_count()}
    (out / "train_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("DONE", json.dumps(info))
    venv.close()


if __name__ == "__main__":
    main()
