import os
import wandb
import numpy as np
import torch
import collections
import pathlib
import tqdm
import h5py
import math
import dill
import wandb.sdk.data_types.video as wv
from equi_diffpo.gym_util.async_vector_env import AsyncVectorEnv
from equi_diffpo.gym_util.sync_vector_env import SyncVectorEnv
from equi_diffpo.gym_util.multistep_wrapper import MultiStepWrapper
from equi_diffpo.gym_util.video_recording_wrapper import VideoRecordingWrapper, VideoRecorder
from equi_diffpo.model.common.rotation_transformer import RotationTransformer

from equi_diffpo.policy.base_image_policy import BaseImagePolicy
from equi_diffpo.common.pytorch_util import dict_apply
from equi_diffpo.env_runner.base_image_runner import BaseImageRunner
from equi_diffpo.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils


def create_env(env_meta, shape_meta, enable_render=True):
    modality_mapping = collections.defaultdict(list)
    for key, attr in shape_meta['obs'].items():
        modality_mapping[attr.get('type', 'low_dim')].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False, 
        render_offscreen=enable_render,
        use_image_obs=enable_render, 
    )
    return env


class RobomimicImageRunner(BaseImageRunner):
    """
    Robomimic envs already enforces number of steps.
    """

    def __init__(self, 
            output_dir,
            dataset_path,
            shape_meta:dict,
            n_train=10,
            n_train_vis=3,
            run_train_rollouts: bool = False,
            train_start_idx=0,
            n_test=20,
            n_test_vis=20,
            test_start_seed=10000,
            max_steps=400,
            n_obs_steps=2,
            n_action_steps=8,
            render_obs_key='agentview_image',
            fps=10,
            crf=22,
            past_action=False,
            abs_action=False,
            tqdm_interval_sec=5.0,
            n_envs=None,
            video_width=84,
            video_height=84,
            video_camera=None,
            obs_key_aliases=None
        ):
        super().__init__(output_dir)
        self.obs_key_aliases = obs_key_aliases or {}

        train_rollout_count = n_train if run_train_rollouts else 0
        if n_envs is None:
            n_envs = train_rollout_count + n_test

        # assert n_obs_steps <= n_action_steps
        dataset_path = os.path.expanduser(dataset_path)
        robosuite_fps = 20
        steps_per_render = max(robosuite_fps // fps, 1)

        video_camera = video_camera or render_obs_key.replace('_image', '')

        # read from dataset
        env_meta = FileUtils.get_env_metadata_from_dataset(
            dataset_path)
        # disable object state observation
        env_meta['env_kwargs']['use_object_obs'] = False

        rotation_transformer = None
        if abs_action:
            env_meta['env_kwargs']['controller_configs']['control_delta'] = False
            rotation_transformer = RotationTransformer('axis_angle', 'rotation_6d')

        def env_fn():
            robomimic_env = create_env(
                env_meta=env_meta, 
                shape_meta=shape_meta
            )
            # Robosuite's hard reset causes excessive memory consumption.
            # Disabled to run more envs.
            # https://github.com/ARISE-Initiative/robosuite/blob/92abf5595eddb3a845cd1093703e5a3ccd01e77e/robosuite/environments/base.py#L247-L248
            robomimic_env.env.hard_reset = False
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env,
                        shape_meta=shape_meta,
                        init_state=None,
                        render_obs_key=render_obs_key
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                    camera_name=video_camera,
                    width=video_width,
                    height=video_height,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )
        
        # For each process the OpenGL context can only be initialized once
        # Since AsyncVectorEnv uses fork to create worker process,
        # a separate env_fn that does not create OpenGL context (enable_render=False)
        # is needed to initialize spaces.
        def dummy_env_fn():
            robomimic_env = create_env(
                    env_meta=env_meta, 
                    shape_meta=shape_meta,
                    enable_render=False
                )
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env,
                        shape_meta=shape_meta,
                        init_state=None,
                        render_obs_key=render_obs_key
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec='h264',
                        input_pix_fmt='rgb24',
                        crf=crf,
                        thread_type='FRAME',
                        thread_count=1
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                    camera_name=video_camera,
                    width=video_width,
                    height=video_height,
                ),
                n_obs_steps=n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps
            )

        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()
        env_init_fn_dills = list()

        # train (optional)
        if run_train_rollouts:
            with h5py.File(dataset_path, 'r') as f:
                for i in range(n_train):
                    train_idx = train_start_idx + i
                    enable_render = True  # record video for every train rollout
                    init_state = f[f'data/demo_{train_idx}/states'][0]

                    def init_fn(env, init_state=init_state, 
                        enable_render=enable_render):
                        # setup rendering
                        # video_wrapper
                        assert isinstance(env.env, VideoRecordingWrapper)
                        env.env.video_recoder.stop()
                        env.env.file_path = None
                        if enable_render:
                            filename = pathlib.Path(output_dir).joinpath(
                                'media', wv.util.generate_id() + ".mp4")
                            filename.parent.mkdir(parents=False, exist_ok=True)
                            filename = str(filename)
                            env.env.file_path = filename

                        # switch to init_state reset
                        assert isinstance(env.env.env, RobomimicImageWrapper)
                        env.env.env.init_state = init_state

                    env_seeds.append(train_idx)
                    env_prefixs.append('train/')
                    env_init_fn_dills.append(dill.dumps(init_fn))
        
        # test
        for i in range(n_test):
            seed = test_start_seed + i
            enable_render = True  # record video for every test rollout

            def init_fn(env, seed=seed, 
                enable_render=enable_render):
                # setup rendering
                # video_wrapper
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath(
                        'media', wv.util.generate_id() + ".mp4")
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename

                # switch to seed reset
                assert isinstance(env.env.env, RobomimicImageWrapper)
                env.env.env.init_state = None
                env.seed(seed)

            env_seeds.append(seed)
            env_prefixs.append('test/')
            env_init_fn_dills.append(dill.dumps(init_fn))

        env = AsyncVectorEnv(env_fns, dummy_env_fn=dummy_env_fn)

        self.env_meta = env_meta
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.past_action = past_action
        self.max_steps = max_steps
        self.rotation_transformer = rotation_transformer
        self.abs_action = abs_action
        self.tqdm_interval_sec = tqdm_interval_sec

    def run(self, policy: BaseImagePolicy, move_obj: bool = False):
        device = policy.device
        dtype = policy.dtype
        env = self.env
        
        # plan for rollout
        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        # allocate data
        all_video_paths = [None] * n_inits
        all_success = [None] * n_inits
        all_returns = [None] * n_inits
        all_horizons = [None] * n_inits

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0,this_n_active_envs)
            
            this_init_fns = self.env_init_fn_dills[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                this_init_fns.extend([self.env_init_fn_dills[0]]*n_diff)
            assert len(this_init_fns) == n_envs

            active_mask = np.zeros(n_envs, dtype=bool)
            active_mask[:this_n_active_envs] = True
            finished_mask = np.zeros(n_envs, dtype=bool)
            return_accum = np.zeros(n_envs, dtype=float)
            horizon_accum = np.zeros(n_envs, dtype=float)

            # init envs
            env.call_each('run_dill_function', 
                args_list=[(x,) for x in this_init_fns])

            # start rollout
            obs = env.reset()
            past_action = None
            policy.reset()
            success_flags = np.zeros(n_envs, dtype=bool)

            # Lift task
            MOVE_OBJ = move_obj
            OBJ_Y_IDX = 11
            STEP_DY = 0.01
            MIN_Y, MAX_Y = -0.03, 0.03
            N_MOVE = 10  # period

            # coffee task
            # initial_placement_bounds = env.env.env.env._get_initial_placement_bounds() # check
            # TODO: add support for x direction
            MOVE_OBJ = move_obj
            OBJ_X_IDX = 10
            OBJ_Y_IDX = 11
            # MIN_Y, MAX_Y = 0.17, 0.23
            MIN_Y, MAX_Y = -0.23, -0.17
            MIN_X, MAX_X = -0.13, -0.07
            N_MOVE = 4  # period

            def _init_motion(e):
                base = e.env.env.env
                if not hasattr(base, "_obj_dir"):
                    base._obj_dir = 1
                base._accum_steps = 0
                e._last_obj_delta_y = 0.0  

            def _move_obj_fn(e, n_sim_steps, idx=OBJ_Y_IDX, dy=STEP_DY, y_min=MIN_Y, y_max=MAX_Y, every=N_MOVE):
                base = e.env.env.env  # MultiStepWrapper -> VideoRecordingWrapper -> RobomimicImageWrapper -> EnvRobosuite
                if not hasattr(base, "_obj_dir"):
                    base._obj_dir = 1
                    base._accum_steps = 0

                # accumulate simulator steps and compute how many moves to apply
                base._accum_steps += int(n_sim_steps)
                n_moves = base._accum_steps // every
                base._accum_steps = base._accum_steps % every

                if n_moves <= 0:
                    return

                st = base.get_state()
                y = float(st["states"][idx])

                for _ in range(int(n_moves)):
                    step = dy * base._obj_dir
                    y_new = y + step
                    if y_new > y_max:
                        overflow = y_new - y_max
                        base._obj_dir = -1
                        y = y_max - overflow  # reflect at max
                    elif y_new < y_min:
                        under = y_min - y_new
                        base._obj_dir = 1
                        y = y_min + under     # reflect at min
                    else:
                        y = y_new

                st["states"][idx] = np.clip(y, y_min, y_max)
                e._last_obj_delta_y = STEP_DY * base._obj_dir
                base.reset_to(st)

            def _noop_fn(e):
                return

            def _success_fn(e):
                base = e.env.env.env  # MultiStepWrapper -> VideoRecordingWrapper -> RobomimicImageWrapper -> EnvRobosuite
                res = base.is_success()
                if isinstance(res, dict):
                    return bool(res.get("task", False))
                return bool(res)

            def _noop_success(e):
                return False

            # initialize motion state in all env workers
            env.call_each('run_dill_function', args_list=[(dill.dumps(_init_motion),)] * n_envs)

            env_name = self.env_meta['env_name']
            pbar = tqdm.tqdm(total=self.max_steps, desc=f"Eval {env_name}Image {chunk_idx+1}/{n_chunks}", 
                leave=False, mininterval=self.tqdm_interval_sec)
            
            while not np.all(finished_mask | (~active_mask)):
                # create obs dict
                np_obs_dict = self._apply_obs_aliases(dict(obs))
                if self.past_action and (past_action is not None):
                    np_obs_dict['past_action'] = past_action[
                        :,-(self.n_obs_steps-1):].astype(np.float32)
                
                # device transfer
                obs_dict = dict_apply(np_obs_dict, 
                    lambda x: torch.from_numpy(x).to(
                        device=device))

                # run policy
                with torch.no_grad():
                    action_dict = policy.predict_action(obs_dict)

                # device_transfer
                np_action_dict = dict_apply(action_dict,
                    lambda x: x.detach().to('cpu').numpy())

                action = np_action_dict['action']
                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")
                
                # step env
                env_action = action
                if self.abs_action:
                    env_action = self.undo_transform_action(action)

                if MOVE_OBJ:
                    substeps = int(action.shape[1])
                    def _move_obj_tick(e, _n=substeps):
                        return _move_obj_fn(e, n_sim_steps=_n)

                    args_list = ([(dill.dumps(_move_obj_tick),)] * this_n_active_envs) + \
                                ([(dill.dumps(_noop_fn),)] * (n_envs - this_n_active_envs))
                    env.call_each('run_dill_function', args_list=args_list)

                obs, reward, done, info = env.step(env_action)
                done = np.array(done, dtype=bool)
                # accumulate rewards and horizon only for active envs
                return_accum += reward * active_mask
                horizon_accum += action.shape[1] * active_mask
                success_step = np.array(
                    env.call_each(
                        'run_dill_function',
                        args_list=[(dill.dumps(_success_fn),)] * this_n_active_envs + \
                                  [(dill.dumps(_noop_success),)] * (n_envs - this_n_active_envs)
                    ),
                    dtype=bool
                )
                success_flags = np.logical_or(success_flags, success_step)
                finished_mask = done | success_flags | (~active_mask)
                past_action = action

                # update pbar
                pbar.update(action.shape[1])
            pbar.close()

            # pull success flags at end of rollout for active envs
            # collect data for this round
            all_video_paths[this_global_slice] = env.render()[this_local_slice]
            all_success[this_global_slice] = success_flags[this_local_slice]
            all_returns[this_global_slice] = return_accum[this_local_slice]
            all_horizons[this_global_slice] = horizon_accum[this_local_slice]
        # clear out video buffer
        _ = env.reset()
        
        # log
        success_rates = collections.defaultdict(list)
        log_data = dict()
        # results reported in the paper are generated using the commented out line below
        # which will only report and average metrics from first n_envs initial condition and seeds
        # fortunately this won't invalidate our conclusion since
        # 1. This bug only affects the variance of metrics, not their mean
        # 2. All baseline methods are evaluated using the same code
        # to completely reproduce reported numbers, uncomment this line:
        # for i in range(len(self.env_fns)):
        # and comment out this line
        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            success_flag = bool(all_success[i])
            log_data[prefix+f'sim_success_{seed}'] = float(success_flag)

            # visualize sim
            video_path = all_video_paths[i]
            if video_path is not None:
                sim_video = wandb.Video(video_path)
                log_data[prefix+f'sim_video_{seed}'] = sim_video
            
            success_rates[prefix].append(success_flag)
            log_data[prefix+f'return_{seed}'] = float(all_returns[i])
            log_data[prefix+f'horizon_{seed}'] = float(all_horizons[i])
        
        # log aggregate metrics
        for prefix, value in success_rates.items():
            log_data[prefix+'success_rate'] = float(np.mean(value))

        # store per-episode aggregates for downstream printing
        log_data["_episode_returns"] = [float(x) for x in all_returns if x is not None]
        log_data["_episode_horizons"] = [float(x) for x in all_horizons if x is not None]
        log_data["_episode_success"] = [bool(x) for x in all_success if x is not None]

        return log_data

    def undo_transform_action(self, action):
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm
            action = action.reshape(-1,2,10)

        d_rot = action.shape[-1] - 4
        pos = action[...,:3]
        rot = action[...,3:3+d_rot]
        gripper = action[...,[-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([
            pos, rot, gripper
        ], axis=-1)

        if raw_shape[-1] == 20:
            # dual arm
            uaction = uaction.reshape(*raw_shape[:-1], 14)

        return uaction

    def _apply_obs_aliases(self, obs_dict):
        """
        Replace expected keys with alternative sources.
        Example: {"agentview_image": "sideview_image"} means
        obs["agentview_image"] = obs["sideview_image"] and we drop "sideview_image"
        to avoid normalizer key mismatches.
        """
        if not self.obs_key_aliases:
            return obs_dict
        out = dict(obs_dict)
        for dst, src in self.obs_key_aliases.items():
            if src in out:
                out[dst] = out[src]
        # Drop source keys so normalizer doesn't see unknown image keys
        for _, src in self.obs_key_aliases.items():
            out.pop(src, None)
        return out
