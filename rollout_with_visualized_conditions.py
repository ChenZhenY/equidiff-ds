#!/usr/bin/env python3
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

import argparse
import math
import pathlib
import sys
from typing import Dict, Any, List, Optional

import imageio
import numpy as np
import torch
from PIL import Image
import matplotlib.cm as cm
import hydra.utils as hyu
from omegaconf import OmegaConf
from tqdm import tqdm

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from equi_diffpo.workspace.train_equi_workspace import TrainEquiWorkspace
from equi_diffpo.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from equi_diffpo.gym_util.multistep_wrapper import MultiStepWrapper
from equi_diffpo.common.pytorch_util import dict_apply
from equi_diffpo.model.common.rotation_transformer import RotationTransformer
from equi_diffpo.policy.diffusion_unet_hybrid_image_policy import DiffusionUnetHybridImagePolicy
from equi_diffpo.policy.diffusion_equi_unet_cnn_enc_policy import DiffusionEquiUNetCNNEncPolicy
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils


def build_single_env(dataset_path: str,
                     shape_meta: Dict[str, Any],
                     render_obs_key: str,
                     n_obs_steps: int,
                     n_action_steps: int,
                     max_steps: int,
                     abs_action: bool) -> Dict[str, Any]:
    # match robomimic modality mapping
    modality_mapping = {}
    for key, attr in shape_meta["obs"].items():
        modality_mapping.setdefault(attr.get("type", "low_dim"), []).append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

    env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)
    env_meta["env_kwargs"]["use_object_obs"] = False
    if abs_action:
        # match env_runner behavior: disable delta control when using absolute actions
        ctrl_cfg = env_meta["env_kwargs"].setdefault("controller_configs", {})
        ctrl_cfg["control_delta"] = False
    robomimic_env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=True,
        use_image_obs=True,
    )
    # robosuite hard reset is memory-heavy
    robomimic_env.env.hard_reset = False

    wrapper = RobomimicImageWrapper(
        env=robomimic_env,
        shape_meta=shape_meta,
        init_state=None,
        render_obs_key=render_obs_key,
    )
    env = MultiStepWrapper(
        wrapper,
        n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps,
        max_episode_steps=max_steps,
    )
    return {"env": env, "env_meta": env_meta}


def get_base_env(env):
    base = env
    while hasattr(base, "env"):
        base = base.env
    return base


def find_stateful_env(env):
    """
    Traverse .env chain and return the first object that implements
    get_state/reset_to (robosuite EnvRobosuite or underlying sim env).
    """
    cur = env
    while True:
        if hasattr(cur, "get_state") and callable(getattr(cur, "get_state", None)) \
            and hasattr(cur, "reset_to") and callable(getattr(cur, "reset_to", None)):
            return cur
        if hasattr(cur, "env"):
            cur = cur.env
            continue
        break
    return None


def init_motion(base_env):
    if not hasattr(base_env, "_obj_dir"):
        base_env._obj_dir = 1
    base_env._accum_steps = 0
    base_env._last_obj_delta_y = 0.0


def move_obj(base_env, n_sim_steps: int,
             idx: int = 11, dy: float = 0.001,
             y_min: float = -0.3, y_max: float = 0.3,
             every: int = 1):
    if base_env is None:
        return
    if not hasattr(base_env, "_obj_dir"):
        init_motion(base_env)
    base_env._accum_steps += int(n_sim_steps)
    n_moves = base_env._accum_steps // every
    base_env._accum_steps = base_env._accum_steps % every
    if n_moves <= 0:
        return
    st = base_env.get_state()
    y = float(st["states"][idx])
    for _ in range(int(n_moves)):
        step = dy * base_env._obj_dir
        y_new = y + step
        if y_new > y_max:
            overflow = y_new - y_max
            base_env._obj_dir = -1
            y = y_max - overflow
        elif y_new < y_min:
            under = y_min - y_new
            base_env._obj_dir = 1
            y = y_min + under
        else:
            y = y_new
    st["states"][idx] = np.clip(y, y_min, y_max)
    base_env._last_obj_delta_y = dy * base_env._obj_dir
    base_env.reset_to(st)


def undo_transform_action(action: np.ndarray,
                          rot_tf: Optional[RotationTransformer]) -> np.ndarray:
    raw_shape = action.shape
    if raw_shape[-1] == 20:
        action = action.reshape(-1, 2, 10)
    d_rot = action.shape[-1] - 4
    pos = action[..., :3]
    rot = action[..., 3:3 + d_rot]
    gripper = action[..., [-1]]
    if rot_tf is not None:
        rot = rot_tf.inverse(rot)
    uaction = np.concatenate([pos, rot, gripper], axis=-1)
    if raw_shape[-1] == 20:
        uaction = uaction.reshape(*raw_shape[:-1], 14)
    return uaction


def to_uint8(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255).astype(np.uint8)
    return arr


def resize_to_height(img: np.ndarray, h: int) -> np.ndarray:
    pil = Image.fromarray(img)
    w = int(round(img.shape[1] * h / img.shape[0]))
    return np.array(pil.resize((w, h), resample=Image.BILINEAR))


def stack_horizontal(imgs: List[np.ndarray], bg: int = 0) -> np.ndarray:
    heights = [im.shape[0] for im in imgs]
    max_h = max(heights)
    widths = [im.shape[1] for im in imgs]
    total_w = sum(widths)
    canvas = np.full((max_h, total_w, 3), bg, dtype=np.uint8)
    x = 0
    for im in imgs:
        h, w, _ = im.shape
        y = (max_h - h) // 2
        canvas[y:y + h, x:x + w] = im
        x += w
    return canvas


def stack_vertical(imgs: List[np.ndarray], bg: int = 0) -> np.ndarray:
    widths = [im.shape[1] for im in imgs]
    max_w = max(widths)
    total_h = sum(im.shape[0] for im in imgs)
    canvas = np.full((total_h, max_w, 3), bg, dtype=np.uint8)
    y = 0
    for im in imgs:
        h, w, _ = im.shape
        x = (max_w - w) // 2
        canvas[y:y + h, x:x + w] = im
        y += h
    return canvas


def vector_to_heatmap(vec: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if vec is None:
        return None
    flat = np.asarray(vec).astype(np.float32).reshape(-1)
    if flat.size == 0:
        return None
    size = int(math.ceil(math.sqrt(flat.size)))
    padded = np.zeros((size * size,), dtype=np.float32)
    padded[:flat.size] = flat
    grid = padded.reshape(size, size)
    vmin, vmax = grid.min(), grid.max()
    if vmax - vmin < 1e-6:
        norm = np.zeros_like(grid)
    else:
        norm = (grid - vmin) / (vmax - vmin)
    heat = (cm.magma(norm)[..., :3] * 255).astype(np.uint8)
    return heat


def flatten_low_dim(np_obs: Dict[str, np.ndarray],
                    shape_meta: Dict[str, Any]) -> Optional[np.ndarray]:
    parts = []
    for key, attr in shape_meta["obs"].items():
        if attr.get("type", "low_dim") == "low_dim" and key in np_obs:
            parts.append(np_obs[key][-1].reshape(-1))
    if len(parts) == 0:
        return None
    return np.concatenate(parts, axis=0)


def collect_rgb_imgs(np_obs: Dict[str, np.ndarray],
                     shape_meta: Dict[str, Any]) -> List[np.ndarray]:
    imgs = []
    for key, attr in shape_meta["obs"].items():
        if attr.get("type", "low_dim") == "rgb" and key in np_obs:
            img = np_obs[key][-1]
            if img.shape[0] in (1, 3):  # CHW -> HWC
                img = np.moveaxis(img, 0, -1)
            imgs.append(to_uint8(img))
    return imgs


def make_condition_panel(np_obs: Dict[str, np.ndarray],
                         cond_vec: Optional[np.ndarray],
                         shape_meta: Dict[str, Any]) -> np.ndarray:
    rgb_imgs = collect_rgb_imgs(np_obs, shape_meta)
    top = stack_horizontal([resize_to_height(im, 220) for im in rgb_imgs]) if rgb_imgs else None
    bottom_parts: List[np.ndarray] = []

    if isinstance(cond_vec, dict):
        # visualize requested components separately
        for key in ("agentview", "low_dim", "wrist"):
            heat = vector_to_heatmap(cond_vec.get(key))
            if heat is not None:
                bottom_parts.append(resize_to_height(heat, 180))
        if not bottom_parts:
            # fallback: show any available feature block
            for heat in (vector_to_heatmap(v) for v in cond_vec.values()):
                if heat is not None:
                    bottom_parts.append(resize_to_height(heat, 180))
                    break
    else:
        # fallback to previous behavior
        low_vec = flatten_low_dim(np_obs, shape_meta)
        low_heat = vector_to_heatmap(low_vec)
        cond_heat = vector_to_heatmap(cond_vec)
        if low_heat is not None:
            bottom_parts.append(resize_to_height(low_heat, 180))
        if cond_heat is not None:
            bottom_parts.append(resize_to_height(cond_heat, 180))

    bottom = stack_horizontal(bottom_parts) if bottom_parts else None

    panels = [p for p in (top, bottom) if p is not None]
    if not panels:
        panels = [np.zeros((220, 220, 3), dtype=np.uint8)]
    return stack_vertical(panels)


def extract_condition(policy: torch.nn.Module,
                      obs_torch: Dict[str, torch.Tensor]) -> Optional[Dict[str, np.ndarray]]:
    with torch.no_grad():
        if isinstance(policy, DiffusionUnetHybridImagePolicy):
            To = policy.n_obs_steps
            nobs = policy.normalizer.normalize(obs_torch)
            nobs_flat = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
            feats = policy.obs_encoder(nobs_flat)
            return {"feat": feats.reshape(obs_torch["agentview_image"].shape[0], -1).cpu().numpy()}
        if isinstance(policy, DiffusionEquiUNetCNNEncPolicy):
            nobs = policy.normalizer.normalize(obs_torch)
            enc = policy.enc
            To = policy.n_obs_steps
            B = obs_torch["agentview_image"].shape[0]

            # agentview encoder output (regular representation flattened)
            obs = nobs["agentview_image"][:, :To, ...]
            obs_bt = obs.reshape(-1, *obs.shape[2:])
            obs_bt = enc.crop_randomizer(obs_bt)
            agent_feat = enc.enc_obs(obs_bt).tensor.reshape(B, To, -1)[:, -1, :]

            # wrist (in-hand) encoder output
            ih = nobs["robot0_eye_in_hand_image"][:, :To, ...]
            ih_bt = ih.reshape(-1, *ih.shape[2:])
            ih_bt = enc.crop_randomizer(ih_bt)
            wrist_feat = enc.enc_ih(ih_bt).reshape(B, To, -1)[:, -1, :]

            # low-dim terms assembled the same way as the encoder
            ee_pos = nobs["robot0_eef_pos"][:, :To, :].reshape(-1, 3)
            ee_quat = nobs["robot0_eef_quat"][:, :To, :].reshape(-1, 4)
            ee_q = nobs["robot0_gripper_qpos"][:, :To, :].reshape(-1, 2)
            ee_rot = enc.get6DRotation(ee_quat)
            pos_xy = ee_pos[:, 0:2]
            pos_z = ee_pos[:, 2:3]
            low_dim = torch.cat(
                [
                    pos_xy,
                    ee_rot[:, 0:1],
                    ee_rot[:, 3:4],
                    ee_rot[:, 1:2],
                    ee_rot[:, 4:5],
                    ee_rot[:, 2:3],
                    ee_rot[:, 5:6],
                    pos_z,
                    ee_q,
                ],
                dim=-1,
            ).reshape(B, To, -1)[:, -1, :]

            return {
                "agentview": agent_feat.cpu().numpy(),
                "low_dim": low_dim.cpu().numpy(),
                "wrist": wrist_feat.cpu().numpy(),
            }
        # fallback: just return None
        return None


def compose_frames(records: List[Dict[str, Any]],
                   shape_meta: Dict[str, Any],
                   target_height: int,
                   writer):
    for rec in tqdm(records, desc="Composing video", leave=False):
        env_frame = to_uint8(rec["frame"])
        cond_panel = make_condition_panel(rec["obs"], rec["cond_vec"], shape_meta)
        cond_panel = resize_to_height(cond_panel, env_frame.shape[0])
        combined = stack_horizontal([env_frame, cond_panel])
        writer.append_data(combined)


def run_rollout(policy,
                env,
                shape_meta: Dict[str, Any],
                max_steps: int,
                video_width: int,
                video_height: int,
                render_camera: str,
                abs_action: bool,
                seed: Optional[int]) -> List[Dict[str, Any]]:
    device = policy.device
    dtype = policy.dtype
    records = []

    rot_tf = RotationTransformer("axis_angle", "rotation_6d") if abs_action else None
    if seed is not None:
        try:
            env.env.seed(seed)
        except Exception:
            pass
    obs = env.reset()
    base_env = find_stateful_env(env)
    if base_env is not None:
        init_motion(base_env)
    else:
        print("Warning: could not find stateful env with get_state/reset_to; object motion disabled.")
    policy.reset()
    done = False
    step_idx = 0

    pbar = tqdm(total=max_steps, desc="Rollout", leave=False)
    while not done and step_idx < max_steps:
        np_obs = obs  # dict of np arrays, shapes To x ...
        batched_np_obs = dict_apply(np_obs, lambda x: np.expand_dims(x, axis=0))
        obs_torch = dict_apply(batched_np_obs, lambda x: torch.from_numpy(x).to(device=device, dtype=dtype))
        cond_vec = extract_condition(policy, obs_torch)
        with torch.no_grad():
            action_dict = policy.predict_action(obs_torch)
        np_action = action_dict["action"].detach().cpu().numpy()[0]  # ToA x Da
        env_action = undo_transform_action(np_action, rot_tf) if abs_action else np_action
        move_obj(base_env, n_sim_steps=np_action.shape[0])
        obs, reward, done, info = env.step(env_action)
        frame = env.env.render(
            mode="rgb_array",
            camera_name=render_camera,
            width=video_width,
            height=video_height,
        )
        records.append({
            "frame": frame,
            "obs": np_obs,
            "cond_vec": None if cond_vec is None else (
                {k: v[0] for k, v in cond_vec.items()} if isinstance(cond_vec, dict) else cond_vec[0]
            ),
        })
        step_idx += 1
        pbar.update(1)
    pbar.close()
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to workspace checkpoint (*.ckpt)")
    ap.add_argument("--dataset", required=True, help="Path to robomimic dataset hdf5")
    ap.add_argument("--task", default=None, help="Optional task name override (e.g., lift)")
    ap.add_argument("--out", default="rollouts_out", help="Output directory")
    ap.add_argument("--out-name", default="condition_rollout.mp4", help="MP4 filename in out/media")
    ap.add_argument("--device", default=None, help="Override device, e.g., cuda:0 or cpu")
    ap.add_argument("--fps", type=int, default=20, help="FPS for the combined video")
    ap.add_argument("--video-width", type=int, default=480)
    ap.add_argument("--video-height", type=int, default=480)
    ap.add_argument("--seed", type=int, default=100000, help="Env seed for reproducibility")
    ap.add_argument("--n-rollouts", type=int, default=20, help="Number of episodes to visualize")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out)
    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    video_path = media_dir / args.out_name

    ws: TrainEquiWorkspace = TrainEquiWorkspace.create_from_checkpoint(args.ckpt)
    ws._output_dir = str(out_dir)
    if args.task is not None:
        ws.cfg.task_name = args.task
    ws.cfg.dataset_path = args.dataset
    if hasattr(ws.cfg.task, "env_runner"):
        er = ws.cfg.task.env_runner
        er.n_test = 1
        if "n_train" in er:
            er.n_train = 0
        if "run_train_rollouts" in er:
            er.run_train_rollouts = False
    OmegaConf.resolve(ws.cfg)

    dataset = hyu.instantiate(ws.cfg.task.dataset)
    normalizer = dataset.get_normalizer()
    ws.model.set_normalizer(normalizer)
    if ws.cfg.training.use_ema and ws.ema_model is not None:
        ws.ema_model.set_normalizer(normalizer)

    device_str = args.device if args.device is not None else ws.cfg.training.device
    device = torch.device(device_str)
    ws.model.to(device)
    if ws.cfg.training.use_ema and ws.ema_model is not None:
        ws.ema_model.to(device)

    policy = ws.ema_model if (ws.cfg.training.use_ema and ws.ema_model is not None) else ws.model
    policy.eval()

    env_runner_cfg = ws.cfg.task.env_runner
    shape_meta = ws.cfg.shape_meta
    env_bundle = build_single_env(
        dataset_path=args.dataset,
        shape_meta=shape_meta,
        render_obs_key=env_runner_cfg.render_obs_key,
        n_obs_steps=env_runner_cfg.n_obs_steps,
        n_action_steps=env_runner_cfg.n_action_steps,
        max_steps=env_runner_cfg.max_steps,
        abs_action=getattr(env_runner_cfg, "abs_action", False),
    )
    env = env_bundle["env"]
    render_camera = getattr(env_runner_cfg, "video_camera", None) or env_runner_cfg.render_obs_key.replace("_image", "")
    writer = imageio.get_writer(video_path, fps=args.fps)
    try:
        for i in range(args.n_rollouts):
            seed_i = None if args.seed is None else args.seed + i
            print(f"Starting rollout {i+1}/{args.n_rollouts} (seed={seed_i})")
            records = run_rollout(
                policy=policy,
                env=env,
                shape_meta=shape_meta,
                max_steps=env_runner_cfg.max_steps,
                video_width=args.video_width,
                video_height=args.video_height,
                render_camera=render_camera,
                abs_action=getattr(env_runner_cfg, "abs_action", False),
                seed=seed_i,
            )
            compose_frames(records, shape_meta, args.video_height, writer)
    finally:
        writer.close()
    print(f"Saved combined video to: {video_path}")


if __name__ == "__main__":
    main()
