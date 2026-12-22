"""Run a trained agent: score it, watch it, or record a video.

uv run rl-eval runs/cartpole_20261213-120000                  # score over 10 episodes
uv run rl-eval runs/cartpole_20261213-120000 --show           # watch it live (q to quit)
uv run rl-eval runs/cartpole_20261213-120000 --record         # save runs/.../video.mp4
uv run rl-eval runs/... --model final_model --episodes 50
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from rl.common import get_algo, load_config, load_normalization, make_env


def main():
    p = argparse.ArgumentParser(description="Evaluate a trained agent.")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--model", default="best_model", help="best_model, final_model, or a checkpoint path")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--show", action="store_true", help="open a window")
    p.add_argument("--record", action="store_true", help="save video.mp4 in the run folder")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of the best action")
    args = p.parse_args()

    cfg = load_config(args.run_dir / "config.yaml")
    render = args.show or args.record
    env = make_env(cfg, n_envs=1, seed=cfg["seed"] + 2000, render=render)
    model_path = args.run_dir / f"{args.model}.zip" if "/" not in args.model else Path(args.model)
    if cfg["normalize"]:
        env = load_normalization(model_path, env)
    model = get_algo(cfg["algo"]).load(model_path, device="cpu")

    writer = None
    fps = env.get_attr("metadata")[0].get("render_fps") or 30
    returns, lengths, successes = [], [], []
    obs = env.reset()
    state, starts = None, np.ones((1,), dtype=bool)  # used by recurrent policies only
    while len(returns) < args.episodes:
        action, state = model.predict(
            obs, state=state, episode_start=starts, deterministic=not args.stochastic
        )
        obs, _, dones, infos = env.step(action)
        starts = dones
        if render:
            frame = cv2.cvtColor(env.get_images()[0], cv2.COLOR_RGB2BGR)
            if args.record:
                if writer is None:
                    h, w = frame.shape[:2]
                    out = str(args.run_dir / "video.mp4")
                    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                writer.write(frame)
            if args.show:
                cv2.imshow("rl-eval (q to quit)", frame)
                if cv2.waitKey(int(1000 / fps)) & 0xFF == ord("q"):
                    break
        if dones[0]:
            ep = infos[0]["episode"]  # added by the Monitor wrapper: real (unnormalized) return
            returns.append(ep["r"])
            lengths.append(ep["l"])
            if "is_success" in infos[0]:
                successes.append(infos[0]["is_success"])
            print(f"episode {len(returns)}: return {ep['r']:.2f}, length {ep['l']}")

    env.close()
    if writer:
        writer.release()
        print(f"Saved {args.run_dir / 'video.mp4'}")
    cv2.destroyAllWindows()
    if returns:
        print(
            f"\nMean return {np.mean(returns):.2f} ± {np.std(returns):.2f} over {len(returns)} episodes, "
            f"mean length {np.mean(lengths):.0f}"
        )
    if successes:
        print(f"Success rate {np.mean(successes):.0%}")


if __name__ == "__main__":
    main()
