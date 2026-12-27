"""Training loop for DiT and the Quality Network."""

import json
import math
import os
from pathlib import Path
import random
import signal
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_loaders.geometry import rotation_6d_to_matrix, matrix_to_axis_angle
from data_loaders.shared_qn import SharedQNClips, collate_qn
from data_loaders.tcanon import state_rot_is_column
from data_loaders.training_dataset import collate_training, qn_targets, uses_joint_motion_loss
from utils.checkpoint import normalize_model_options
from utils.mano import create_mano_layers
from utils.model_util import create_model_and_scheduler
from utils.normalizer import Normalizer
from utils.dataset_config import validate_dataset_config
from utils.window_util import camera_to_window_relative


def quality_channels(quality):
    """Scatter [left wrist, left fingers, right wrist, right fingers] over the state."""
    B, T, _ = quality.shape
    channels = quality.new_zeros(B, 108, T)
    for hand, offset in enumerate((0, 54)):
        wrist = quality[:, :, hand * 2].unsqueeze(1)
        fingers = quality[:, :, hand * 2 + 1].unsqueeze(1)
        channels[:, offset:offset + 6] = wrist
        channels[:, offset + 51:offset + 54] = wrist
        channels[:, offset + 6:offset + 51] = fingers
    return channels


def atomic_save(value, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as handle:
        temporary = handle.name
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_run_paths(save_dir, resume=None, initialize=None):
    for flag, value in (("--save_dir", save_dir), ("--resume_checkpoint", resume),
                        ("--init_checkpoint", initialize)):
        if value is not None and not str(value).strip():
            raise ValueError(f"{flag} must be a nonempty path")
    directory = Path(save_dir)
    if directory.exists() and not directory.is_dir():
        raise ValueError("--save_dir must be a directory")
    if directory.is_dir() and any(directory.iterdir()):
        if resume is None or directory.resolve() != Path(resume).resolve().parent:
            raise ValueError("Use an empty save directory or resume in the checkpoint directory")
        if (directory / "args.json").is_symlink():
            raise ValueError("Cannot overwrite a linked args.json")


class HandTrainLoop:
    def __init__(self, config, training, validation, *, device, save_dir, resume=None, initialize=None):
        dataset = validate_dataset_config(config)
        for label, clips in (("training", training), ("validation", validation)):
            if getattr(clips, "dataset", None) != dataset:
                raise ValueError(f"{label} dataset must be {dataset!r}")
        validate_run_paths(save_dir, resume, initialize)
        self.config, self.training, self.validation = config, training, validation
        self.collate = collate_qn if isinstance(dataset, dict) else collate_training
        self.device, self.save_dir = torch.device(device), Path(save_dir)
        batches = math.ceil(len(training) / config["batch_size"])
        self.planned_steps = config["num_epochs"] * batches
        resume_state = None
        if resume:
            resume_state = torch.load(resume, map_location="cpu", weights_only=False)
            self._validate_resume(resume_state)
        self.model, self.qn, self.gate, self.sampler = create_model_and_scheduler(
            type("Config", (), config)())
        for module in (self.model, self.qn, self.gate):
            module.to(self.device)
        self.is_dit = config["train_mode"] == "dit_only"
        self.active = (self.model, self.gate) if self.is_dit else (self.qn,)
        for module in (self.model, self.qn, self.gate):
            module.requires_grad_(module in self.active)
            module.train(module in self.active)
        self.parameters = [parameter for module in self.active for parameter in module.parameters()]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=config["lr"], weight_decay=config["weight_decay"])
        warmup = config["warmup_steps"]
        start = config["warmup_start_factor"]

        def multiplier(step):
            if step < warmup:
                return start + (1.0 - start) * step / warmup
            progress = min((step - warmup) / max(self.planned_steps - warmup, 1), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))
        self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, multiplier)
        self.amp = config["amp"] and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step, self.epoch, self.offset = 0, 0, 0
        self.best, self.wait = None, 0
        self.normalizer, self.mano = None, None
        if self.is_dit:
            self.normalizer = Normalizer(config["normalizer_dir"]).to(self.device)
            left, right = create_mano_layers(config["mano_dir"], config["tcanon_mano_left"])
            self.mano = [left.to(self.device).requires_grad_(False), right.to(self.device).requires_grad_(False)]
        if resume:
            self.restore(resume, _state=resume_state)
            self._restore_metrics(Path(resume))
        elif initialize:
            state = torch.load(initialize, map_location=self.device, weights_only=False)
            for key, module in (("model", self.model), ("quality_net", self.qn), ("quality_gate", self.gate)):
                module.load_state_dict(state[key], strict=True)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        (self.save_dir / "args.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")

    def state(self):
        return {
            "model": self.model.state_dict(), "quality_net": self.qn.state_dict(),
            "quality_gate": self.gate.state_dict(), "step": self.step,
            "training_state": {
                "version": 1, "config": self.config, "epoch": self.epoch, "offset": self.offset,
                "best": self.best, "wait": self.wait, "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                "rng_python": random.getstate(), "rng_numpy": np.random.get_state(),
                "rng_torch": torch.get_rng_state(),
                "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "train_ids": self.training.ids, "val_ids": self.validation.ids,
                "device_type": self.device.type,
            },
        }

    def save(self, name="model_last.pt"):
        atomic_save(self.state(), self.save_dir / name)

    def _validate_resume(self, state):
        saved = state.get("training_state") if isinstance(state, dict) else None
        if not isinstance(saved, dict) or type(saved.get("version")) is not int or saved["version"] != 1:
            raise ValueError("Checkpoint has no compatible training state; use --init_checkpoint for weights only")
        old_config = saved.get("config", {})
        if not isinstance(old_config, dict) or old_config.get("dataset") != self.config["dataset"]:
            raise ValueError("Resume dataset differs from the selected dataset")
        old_config = normalize_model_options(old_config)
        validate_dataset_config(old_config)
        for name in ("train_ids", "val_ids"):
            expected = self.training.ids if name == "train_ids" else self.validation.ids
            if saved.get(name) != expected:
                raise ValueError(f"Resume {name} differs from the saved run")
        if saved.get("device_type", self.device.type) != self.device.type:
            raise ValueError("Resume requires the saved training device type")
        old_config.setdefault("warmup_start_factor", self.config["warmup_start_factor"])
        movable = {key for key in self.config if key.endswith(("_dir", "_file"))} | {"workers"}
        old_recipe = {key: value for key, value in old_config.items() if key not in movable}
        recipe = {key: value for key, value in self.config.items() if key not in movable}
        if recipe != old_recipe:
            changed = sorted(key for key in set(recipe) | set(old_recipe) if recipe.get(key) != old_recipe.get(key))
            raise ValueError(f"Resume recipe differs in {changed}; use the saved args.json")
        step, epoch, offset = state.get("step"), saved.get("epoch"), saved.get("offset")
        count, batch = len(self.training), self.config["batch_size"]
        if (any(type(value) is not int or value < 0 for value in (step, epoch, offset)) or
                step > self.planned_steps or epoch > self.config["num_epochs"] or offset > count or
                (offset != count and offset % batch) or
                (epoch == self.config["num_epochs"] and offset) or
                step != epoch * math.ceil(count / batch) + math.ceil(offset / batch)):
            raise ValueError("Checkpoint has inconsistent step, epoch or clip offset")
        wait, best = saved.get("wait"), saved.get("best")
        if ("best" not in saved or type(wait) is not int or not 0 <= wait <= self.config["early_stop_patience"] or
                (best is None and wait) or (best is not None and
                (type(best) not in (int, float) or not math.isfinite(best) or best < 0))):
            raise ValueError("Checkpoint has invalid early-stopping state")
        for key in ("model", "quality_net", "quality_gate"):
            if not isinstance(state.get(key), dict):
                raise ValueError(f"Checkpoint is missing {key} weights")
        for key in ("optimizer", "lr_scheduler", "scaler"):
            if not isinstance(saved.get(key), dict):
                raise ValueError(f"Checkpoint is missing {key} state")
        if saved["lr_scheduler"].get("last_epoch") != step:
            raise ValueError("Checkpoint learning-rate schedule disagrees with the optimizer step")
        for key in ("rng_python", "rng_numpy", "rng_torch", "rng_cuda"):
            if key not in saved:
                raise ValueError(f"Checkpoint is missing {key} state")
        if self.device.type == "cuda" and (not isinstance(saved["rng_cuda"], (list, tuple)) or
                len(saved["rng_cuda"]) != torch.cuda.device_count()):
            raise ValueError("Resume requires the saved CUDA RNG state for each visible device")
        return saved

    def restore(self, path, *, _state=None):
        state = (_state if _state is not None else
                 torch.load(path, map_location="cpu", weights_only=False))
        saved = self._validate_resume(state)
        for key, module in (("model", self.model), ("quality_net", self.qn), ("quality_gate", self.gate)):
            module.load_state_dict(state[key], strict=True)
        self.optimizer.load_state_dict(saved["optimizer"])
        self.lr_scheduler.load_state_dict(saved["lr_scheduler"])
        self.scaler.load_state_dict(saved["scaler"])
        self.step, self.epoch, self.offset = state["step"], saved["epoch"], saved["offset"]
        self.best, self.wait = saved["best"], saved["wait"]
        random.setstate(saved["rng_python"])
        np.random.set_state(saved["rng_numpy"])
        torch.set_rng_state(saved["rng_torch"].cpu())
        if saved["rng_cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["rng_cuda"]])
        print(f"Resumed step {self.step}, epoch {self.epoch}, clip offset {self.offset}", flush=True)

    def to_device(self, batch):
        return {key: value.to(self.device) if torch.is_tensor(value) else value for key, value in batch.items()}

    def conditioning(self, batch):
        quality = torch.nan_to_num(batch["quality_acc_percomp"], nan=0.0).clamp(0, 1)
        per_hand = quality.reshape(*quality.shape[:2], 2, 2).mean(-1)
        tokens = self.gate(batch["proposal"], per_hand,
                           vit_feats_perhand=batch.get("visual_feats_perhand"))
        return quality, {
            "head_motion_feats": camera_to_window_relative(batch["cam_feats"]),
            "obs_gated_tokens": tokens, "scene_feats": batch.get("scene_feats"),
            "betas": batch["betas"], "attention_mask": batch["mask"],
            "crop_info": batch["crop_info"], "q_per_frame": quality,
        }

    def joints(self, state, betas):
        B, T, _ = state.shape
        outputs = []
        for hand, offset in enumerate((0, 54)):
            features = state[..., offset:offset + 54].reshape(B * T, 54).float()
            rotation = rotation_6d_to_matrix(features[:, :6])
            if state_rot_is_column(self.config["tcanon_hand_convention"]):
                rotation = rotation.transpose(-1, -2)
            out = self.mano[hand](
                betas=betas[:, hand * 10:hand * 10 + 10, None].transpose(1, 2).expand(-1, T, -1).reshape(B * T, 10),
                global_orient=matrix_to_axis_angle(rotation), hand_pose=features[:, 6:51],
                transl=features[:, 51:54], return_verts=True)
            outputs.append(out.joints.reshape(B, T, 16, 3))
        return torch.cat(outputs, dim=2)

    def world(self, state, batch):
        world = self.normalizer.inverse(state.transpose(1, 2).float())
        if self.config["trans_residual"]:
            base = batch["trans_base"]
            addition = torch.zeros_like(world)
            addition[..., 51:54], addition[..., 105:108] = base[..., :3], base[..., 3:]
            world = world + addition
        return world

    def _supervised_batch(self, batch, order):
        if qn_targets(batch).any():
            return batch
        size = len(batch["keyid"])
        source = batch["keyid"][0][0] if isinstance(self.training, SharedQNClips) else None
        for offset in range(size, len(order)):
            index = order[(self.offset + offset) % len(order)]
            if source is not None and self.training.ids[index][0] != source:
                continue
            sample = self.training[index]
            if qn_targets(sample).any():
                remaining = order[self.offset + 1:self.offset + size]
                return self.collate([sample, *(self.training[i] for i in remaining)])
        raise ValueError("Training clips have no detected, labelled quality targets")

    def qn_loss(self, batch):
        target = batch["mpjpe_percomp"]
        valid = qn_targets(batch) & batch["mask"].unsqueeze(-1)
        if not valid.any():
            if not self.qn.training:
                return None
            raise ValueError("Batch has no detected, labelled quality targets")
        prediction = self.qn(batch["proposal_cam"], batch["proposal_conf"],
                             cam_feats=batch["cam_feats"], depth_signal=batch["depth_signal"],
                             frame_mask=batch["mask"])
        pred_valid, log_target = prediction.float()[valid], torch.log1p(target[valid])
        mse = (pred_valid - log_target).square().mean()
        wasserstein = (pred_valid.sort().values - log_target.sort().values).abs().mean()
        loss = mse + self.config["qn_wasserstein_loss_weight"] * wasserstein
        mae = (torch.expm1(pred_valid).clamp(min=0) - target[valid]).abs().mean()
        return {"loss": loss, "q_mae": mae, "q_mse": mse, "q_wasserstein": wasserstein,
                "valid_targets": valid.sum()}

    def dit_loss(self, batch):
        x = batch["x"]
        quality, conditioning = self.conditioning(batch)
        q = quality_channels(quality)
        noise, t = torch.randn_like(x), torch.rand(x.shape[0], device=self.device)
        effective = 1.0 - (1.0 - t[:, None, None]) * (1.0 - q)
        noisy = effective * x + (1.0 - effective) * noise
        velocity = self.model(noisy, t, **conditioning)
        target = (1.0 - q) * (x - noise)
        mask = batch["hand_valid"].repeat_interleave(54, dim=-1).transpose(1, 2)
        mask = mask * batch["mask"].unsqueeze(1)
        if mask.sum() == 0:
            raise ValueError("Batch has no annotated hand frames")
        flow = ((velocity - target).square() * mask).sum() / mask.sum()
        endpoint = noisy + (1.0 - t[:, None, None]) * velocity
        smooth = x.new_zeros(())
        if x.shape[-1] >= 3:
            acceleration = endpoint[:, :, 2:] + endpoint[:, :, :-2] - 2 * endpoint[:, :, 1:-1]
            triple_mask = mask[:, :, 2:] * mask[:, :, 1:-1] * mask[:, :, :-2]
            smooth = (acceleration.square() * triple_mask).sum() / triple_mask.sum().clamp(min=1)
        jvel, jacc = x.new_zeros(()), x.new_zeros(())
        if uses_joint_motion_loss(self.config):
            width = min(self.config["fk_loss_frames"], x.shape[-1])
            if width < 3:
                raise ValueError("Joint motion losses require at least three frames")
            start = int(torch.randint(x.shape[-1] - width + 1, ()).item())
            selection = slice(start, start + width)
            with torch.autocast(self.device.type, enabled=False):
                pred = self.joints(self.world(endpoint, batch)[:, selection], batch["betas"])
                truth = self.joints(batch["gt_mano_world_raw"][:, selection], batch["betas"])
                valid = batch["hand_valid"][:, selection].repeat_interleave(16, dim=-1).unsqueeze(-1)
                valid = valid * batch["mask"][:, selection, None, None]
                mv = valid[:, 1:] * valid[:, :-1]
                ma = valid[:, 2:] * valid[:, 1:-1] * valid[:, :-2]
                delta = pred - truth
                jvel = ((delta[:, 1:] - delta[:, :-1]).abs() * mv).sum() / mv.sum().clamp(min=1) / 3
                jacc = ((delta[:, 2:] - 2 * delta[:, 1:-1] + delta[:, :-2]).abs() * ma).sum() / ma.sum().clamp(min=1) / 3
        loss = (flow + self.config["lambda_smooth"] * smooth
                + self.config["lambda_joint_vel"] * jvel + self.config["lambda_joint_acc"] * jacc)
        return {"loss": loss, "flow": flow, "smooth": smooth, "joint_vel": jvel, "joint_acc": jacc}

    @torch.no_grad()
    def validate(self):
        previous = [module.training for module in (self.model, self.qn, self.gate)]
        for module in (self.model, self.qn, self.gate):
            module.eval()
        # Validation must not advance the training RNG stream.
        rng = self.state()["training_state"]
        numerator, denominator = 0.0, 0
        empty_clips = 0
        try:
            torch.manual_seed(self.config["seed"])
            limit = 0 if isinstance(self.config["dataset"], dict) else self.config["eval_num_clips"]
            for index in range(min(len(self.validation), limit or len(self.validation))):
                batch = self.to_device(self.collate([self.validation[index]]))
                if self.is_dit:
                    quality, conditioning = self.conditioning(batch)
                    qh = quality.reshape(1, -1, 2, 2).mean(-1)
                    pred = self.sampler.sample_with_quality_schedule(
                        self.model, tuple(batch["x"].shape), qh[..., 0], qh[..., 1],
                        batch["proposal"].transpose(1, 2), model_kwargs=conditioning,
                        num_steps=self.config["eval_steps"], device=self.device,
                        q_per_dim=quality_channels(quality))
                    pred_j = self.joints(self.world(pred, batch), batch["betas"])
                    gt_j = self.joints(batch["gt_mano_world_raw"], batch["betas"])
                    for hand in range(2):
                        valid = batch["hand_valid"][0, :, hand].bool()
                        if valid.any():
                            error = (pred_j[0, valid, hand * 16:hand * 16 + 16]
                                     - gt_j[0, valid, hand * 16:hand * 16 + 16]).norm(dim=-1).mean() * 1000
                            numerator += float(error)
                            denominator += 1
                else:
                    result = self.qn_loss(batch)
                    if result is None:
                        empty_clips += 1
                        continue
                    count = int(result["valid_targets"])
                    numerator += float(result["q_mae"]) * count
                    denominator += count
        finally:
            for module, train_mode in zip((self.model, self.qn, self.gate), previous):
                module.train(train_mode)
            random.setstate(rng["rng_python"])
            np.random.set_state(rng["rng_numpy"])
            torch.set_rng_state(rng["rng_torch"])
            if rng["rng_cuda"] is not None:
                torch.cuda.set_rng_state_all(rng["rng_cuda"])
        if not denominator or not math.isfinite(numerator):
            raise ValueError("Validation produced no finite, measurable targets")
        score = numerator / denominator
        if self.is_dit:
            self.log({"val_w_mpjpe_mm": score})
        else:
            self.log({"val_q_mae_mm": score, "val_valid_targets": denominator,
                      "val_clips_without_targets": empty_clips})
        return score

    def _restore_metrics(self, checkpoint):
        """Keep completed records and archive any progress after the checkpoint."""
        path = self.save_dir / "metrics.jsonl"
        if not path.exists():
            return
        if checkpoint.resolve().parent != path.resolve().parent:
            raise ValueError("Use a new save directory when resuming from a different run")
        with path.open("rb") as stream:
            offset = 0
            for line in stream:
                if not line.endswith(b"\n") or json.loads(line)["step"] > self.step:
                    break
                offset += len(line)
            else:
                return
            stream.seek(0)
            with tempfile.NamedTemporaryFile(dir=self.save_dir, prefix="metrics.", suffix=".bak",
                                             delete=False) as backup:
                backup.write(stream.read())
            stream.seek(0)
            with tempfile.NamedTemporaryFile(dir=self.save_dir, delete=False) as restored:
                restored.write(stream.read(offset))
        os.replace(restored.name, path)

    def log(self, values):
        values = {key: float(value.detach()) if torch.is_tensor(value) else value for key, value in values.items()}
        record = {"step": self.step, "epoch": self.epoch, **values}
        with (self.save_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)

    def run_loop(self, *, max_steps=None):
        limit = min(self.planned_steps, max_steps) if max_steps is not None else self.planned_steps
        if self.step >= limit:
            print(f"Checkpoint already reached step limit {limit}", flush=True)
            return
        if self.wait >= self.config["early_stop_patience"]:
            print("Checkpoint already reached validation early stopping", flush=True)
            return
        stop_requested = False
        def request_stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True
            print("Stopping after the current step and saving training state", flush=True)
        previous_handler = signal.signal(signal.SIGINT, request_stop)
        try:
            while self.epoch < self.config["num_epochs"] and self.step < limit and not stop_requested:
                self.training.epoch = self.epoch
                generator = torch.Generator().manual_seed(self.config["seed"] + self.epoch)
                order = torch.randperm(len(self.training), generator=generator).tolist()
                loader = DataLoader(
                    self.training, batch_size=self.config["batch_size"], sampler=order[self.offset:],
                    num_workers=self.config["workers"], collate_fn=self.collate,
                    generator=torch.Generator().manual_seed(self.config["seed"] + self.epoch),
                    pin_memory=self.device.type == "cuda")
                for raw in loader:
                    inputs = raw if self.is_dit else self._supervised_batch(raw, order)
                    batch = self.to_device(inputs)
                    self.optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                        losses = self.dit_loss(batch) if self.is_dit else self.qn_loss(batch)
                    if not torch.isfinite(losses["loss"]):
                        raise FloatingPointError("Nonfinite training loss")
                    self.scaler.scale(losses["loss"]).backward()
                    self.scaler.unscale_(self.optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config["gradient_clip"],
                                                          error_if_nonfinite=True)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.lr_scheduler.step()
                    self.step += 1
                    self.offset += len(raw["keyid"])
                    self.log({**losses, "gradient_norm": norm, "lr": self.optimizer.param_groups[0]["lr"]})
                    if self.step % self.config["save_interval"] == 0 and self.offset < len(self.training):
                        self.save()
                    if self.step >= limit or stop_requested:
                        break
                if self.offset >= len(self.training):
                    self.epoch += 1
                    self.offset = 0
                    if self.epoch % self.config["validate_every"] == 0:
                        score = self.validate()
                        improved = self.best is None or score < self.best - self.config["early_stop_min_delta"]
                        if improved:
                            self.best, self.wait = score, 0
                            self.save("model_best.pt")
                        else:
                            self.wait += 1
                        if self.wait >= self.config["early_stop_patience"]:
                            print("Validation early stopping reached", flush=True)
                            break
                    self.save()
        finally:
            signal.signal(signal.SIGINT, previous_handler)
        self.save()
