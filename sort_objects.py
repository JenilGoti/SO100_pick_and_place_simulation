"""Sort the coloured blocks into their stations through LeRobot's sim robot.

Step 1: object types and poses come straight from the simulation
(objects.SimStateSource). The arm is driven only with LeRobot actions.

Local (the env runs inside this process):
    python sort_objects.py --seed 1 --video sort.mp4
Through lerobot-env-server (start it first, see README):
    python sort_objects.py --endpoint tcp/127.0.0.1:7448
"""

import argparse
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def make_robot(env_path, endpoint=None, episode_length=None, render=True, image_size=None):
    from lerobot.envs.configs import EnvClientConfig, HubEnvConfig
    from lerobot.robots.sim_robot import SimRobot, SimRobotConfig

    kwargs = {"episode_length": episode_length} if episode_length else {}
    if not render:
        kwargs["render"] = False
    if image_size:
        kwargs["image_height"], kwargs["image_width"] = image_size
    env_cfg = HubEnvConfig(
        hub_path=env_path,
        trust_remote_code=True,
        make_env_kwargs=kwargs,
        server=EnvClientConfig(endpoint=endpoint) if endpoint else None,
    )
    return SimRobot(SimRobotConfig(env=env_cfg))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", default=None, help="lerobot-env-server endpoint, e.g. tcp/127.0.0.1:7448")
    ap.add_argument("--env-path", default=HERE, help="folder holding env.py (default: this folder)")
    ap.add_argument("--seed", type=int, default=None, help="random layout seed (repeatable)")
    ap.add_argument("--episodes", type=int, default=1, help="layouts to sort, seeds seed, seed+1, ...")
    ap.add_argument("--video", default=None, help="save an MP4 of the run (first episode)")
    ap.add_argument("--camera", choices=("front", "side", "both"), default="both", help="camera(s) in the video")
    ap.add_argument("--no-render", action="store_true",
                    help="skip camera rendering (much faster; local env only; no video or display)")
    ap.add_argument("--small", action="store_true", help="render 320x240 cameras (faster video on slow machines)")
    ap.add_argument("--viewer", action="store_true",
                    help="live MuJoCo window in real time (macOS: start with mjpython, see README)")
    ap.add_argument("--fast", action="store_true", help="with --viewer: run as fast as possible, not real time")
    ap.add_argument("--display", action="store_true", help="show live cameras and joints in Rerun")
    args = ap.parse_args()

    if args.video and "MUJOCO_GL" not in os.environ and os.uname().sysname == "Linux":
        os.environ["MUJOCO_GL"] = "egl"

    from objects import SimStateSource
    from sorter import Sorter

    if args.no_render and (args.video or args.display or args.endpoint):
        ap.error("--no-render cannot be combined with --video, --display or --endpoint")
    # The live viewer draws its own picture, so the env's cameras are not needed for it.
    if args.viewer and not (args.video or args.display or args.endpoint):
        args.no_render = True
    robot = make_robot(args.env_path, args.endpoint, render=not args.no_render,
                       image_size=(240, 320) if args.small else None)
    robot.connect()
    if args.display:
        from lerobot.utils.visualization_utils import init_visualization, log_visualization_data
        init_visualization("rerun", session_name="so100_sort")

    viewer = None
    if args.viewer:
        from live_view import LiveViewer
        viewer = LiveViewer(fps=25, realtime=not args.fast)

    totals = []
    try:
        for ep in range(args.episodes):
            seed = None if args.seed is None else args.seed + ep
            robot.start_episode(seed=seed)
            frames = []
            cams = ("front", "side") if args.camera == "both" else (args.camera,)

            holder = {}

            def on_step(obs, action, _frames=frames, _record=bool(args.video and ep == 0)):
                if _record:
                    _frames.append(np.concatenate([obs[c] for c in cams], axis=1))
                if args.display:
                    log_visualization_data("rerun", observation=obs, action=action)
                if viewer is not None:
                    if not viewer.is_running():
                        raise KeyboardInterrupt("viewer closed")
                    s = holder.get("sorter")
                    viewer.update(obs, robot.latest.obs[SimStateSource.key][0],
                                  status=s.status if s else "", pick=s.pick_target if s else None,
                                  place=s.place_target if s else None)

            sorter = Sorter(robot, SimStateSource(), fps=25, on_step=on_step)
            holder["sorter"] = sorter
            t0 = time.time()
            print(f"--- episode {ep + 1} (seed {seed})")
            summary = sorter.run()
            latest = robot.latest
            n_sorted = int(latest.metrics.get("sorted_blocks", [0])[0]) if latest.metrics else 0
            success = bool(latest.is_success[0])
            for label, why in summary["failed"]:
                print(f"  not sorted: {label} ({why})")
            print(f"  sorted {n_sorted} blocks, success={success}, "
                  f"{len(summary['placed'])} placements, {time.time() - t0:.0f} s wall time")
            totals.append(success)
            if frames:
                import imageio
                imageio.mimsave(args.video, frames, fps=25)
                print(f"  video: {args.video} ({len(frames)} frames)")
    except KeyboardInterrupt:
        print("stopped")
    finally:
        robot.disconnect()
        if viewer is not None:
            if viewer.is_running():
                print("Run finished. Close the MuJoCo window to exit.")
                while viewer.is_running():
                    time.sleep(0.1)
            viewer.close()
    if args.episodes > 1:
        print(f"{sum(totals)}/{len(totals)} layouts fully sorted")


if __name__ == "__main__":
    main()
