"""PPO / MaskablePPO agent wrapper, callbacks, and policy adapter using Stable-Baselines3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from adaptive_rag_rl.baselines.policies import PolicyInterface
from adaptive_rag_rl.env.rag_env import RagEnv


def _mask_fn(env: RagEnv) -> np.ndarray:
    return env.unwrapped.action_masks()


def wrap_env_for_rl(env: RagEnv, use_masking: bool = True) -> Any:
    """Wrap RagEnv with ActionMasker (for MaskablePPO) and SB3 Monitor."""
    wrapped: Any = env
    if use_masking:
        wrapped = ActionMasker(wrapped, _mask_fn)
    wrapped = Monitor(wrapped)
    return wrapped


class RLPolicyAdapter(PolicyInterface):
    """Wraps a trained MaskablePPO or PPO model into the unified PolicyInterface."""

    def __init__(
        self,
        model: MaskablePPO | PPO,
        name: str = "adaptive_ppo",
        use_masking: bool = True,
        deterministic: bool = True,
    ) -> None:
        self.model = model
        self.name = name
        self.use_masking = use_masking
        self.deterministic = deterministic

    def act(self, obs: np.ndarray, env: RagEnv) -> int:
        if self.use_masking and isinstance(self.model, MaskablePPO):
            masks = env.action_masks()
            action, _ = self.model.predict(
                obs,
                action_masks=masks,
                deterministic=self.deterministic,
            )
        else:
            action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return int(action)


class ValidationCheckpointCallback(BaseCallback):
    """Periodically evaluates the RL policy on the validation split and saves the best model."""

    def __init__(
        self,
        val_env: RagEnv,
        save_dir: str | Path,
        eval_freq: int = 2000,
        use_masking: bool = True,
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose)
        self.val_env = val_env
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.eval_freq = max(int(eval_freq), 1)
        self.use_masking = use_masking
        self.best_return = -1e9
        self.history: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        from adaptive_rag_rl.eval.evaluator import evaluate_policy

        adapter = RLPolicyAdapter(
            model=self.model,  # type: ignore[arg-type]
            name="val_check",
            use_masking=self.use_masking,
            deterministic=True,
        )
        summary, _ = evaluate_policy(
            policy=adapter,
            env=self.val_env,
            num_episodes=len(self.val_env.examples),
            show_progress=False,
        )
        net_ret = float(summary["mean_net_return"])
        record = {
            "timesteps": int(self.num_timesteps),
            "val_f1": float(summary["f1"]),
            "val_em": float(summary["em"]),
            "val_cost": float(summary["avg_cost"]),
            "val_chunks": float(summary["avg_chunks"]),
            "val_net_return": net_ret,
        }
        self.history.append(record)

        if self.verbose:
            print(
                f"[Val @ {self.num_timesteps} steps] "
                f"F1={record['val_f1']:.3f} | EM={record['val_em']:.3f} | "
                f"Chunks={record['val_chunks']:.2f} | NetReturn={net_ret:.4f}"
            )

        if net_ret >= self.best_return:
            self.best_return = net_ret
            self.model.save(str(self.save_dir / "best_model.zip"))

        with open(self.save_dir / "training_curve.json", "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return True


def train_ppo_agent(
    train_env: RagEnv,
    val_env: RagEnv | None,
    agent_cfg: dict[str, Any],
    save_dir: str | Path,
    seed: int = 42,
) -> tuple[MaskablePPO | PPO, Path]:
    """Train MaskablePPO (or standard PPO) on RagEnv and save best + final checkpoints."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    algo = str(agent_cfg.get("algorithm", "maskable_ppo")).lower()
    use_masking = algo == "maskable_ppo"
    wrapped_train = wrap_env_for_rl(train_env, use_masking=use_masking)

    hidden_dims = list(agent_cfg.get("hidden_dims", [256, 128]))
    policy_kwargs = {"net_arch": dict(pi=hidden_dims, vf=hidden_dims)}

    common_kwargs = dict(
        policy="MlpPolicy",
        env=wrapped_train,
        learning_rate=float(agent_cfg.get("learning_rate", 3e-4)),
        n_steps=int(agent_cfg.get("n_steps", 256)),
        batch_size=int(agent_cfg.get("batch_size", 64)),
        n_epochs=int(agent_cfg.get("n_epochs", 10)),
        gamma=float(agent_cfg.get("gamma", 0.99)),
        gae_lambda=float(agent_cfg.get("gae_lambda", 0.95)),
        clip_range=float(agent_cfg.get("clip_range", 0.2)),
        ent_coef=float(agent_cfg.get("ent_coef", 0.02)),
        vf_coef=float(agent_cfg.get("vf_coef", 0.5)),
        policy_kwargs=policy_kwargs,
        seed=seed,
        verbose=0,
        device="cpu",  # Small MLP policy trains faster on CPU without GPU transfer overhead
    )

    model: MaskablePPO | PPO
    if use_masking:
        model = MaskablePPO(**common_kwargs)
    else:
        model = PPO(**common_kwargs)

    callbacks = []
    if val_env is not None:
        callbacks.append(
            ValidationCheckpointCallback(
                val_env=val_env,
                save_dir=out_dir,
                eval_freq=int(agent_cfg.get("eval_freq", 2000)),
                use_masking=use_masking,
                verbose=1,
            )
        )

    total_timesteps = int(agent_cfg.get("total_timesteps", 20000))
    model.learn(total_timesteps=total_timesteps, callback=callbacks or None)

    final_path = out_dir / "final_model.zip"
    model.save(str(final_path))
    best_path = out_dir / "best_model.zip"
    if not best_path.exists():
        model.save(str(best_path))

    # Reload best validation checkpoint if available
    loaded = load_trained_agent(best_path, algorithm=algo)
    return loaded, best_path


def load_trained_agent(
    checkpoint_path: str | Path, algorithm: str = "maskable_ppo"
) -> MaskablePPO | PPO:
    """Load a saved MaskablePPO or PPO zip checkpoint."""
    if algorithm.lower() == "maskable_ppo":
        return MaskablePPO.load(str(checkpoint_path), device="cpu")
    return PPO.load(str(checkpoint_path), device="cpu")
