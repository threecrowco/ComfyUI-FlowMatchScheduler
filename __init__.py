# ComfyUI-FlowMatchSigmas / __init__.py
# Robust FlowMatch (Euler/Heun) → SIGMAS for KSampler (Advanced)
# Handles diffusers versions that omit some __init__ kwargs (e.g., timestep_spacing).

from __future__ import annotations
import math
import inspect
from typing import Optional
import torch

try:
    import comfy.model_management as mm
except Exception:
    mm = None  # IDE-safe; Comfy supplies this at runtime

try:
    from diffusers.schedulers import (
        FlowMatchEulerDiscreteScheduler,
        FlowMatchHeunDiscreteScheduler,
    )
except Exception as e:
    raise RuntimeError(
        "Failed to import diffusers FlowMatch schedulers. "
        "Ensure ComfyUI-Manager installed requirements.txt (diffusers>=0.29.0)."
    ) from e


def _device():
    return mm.get_torch_device() if mm else torch.device("cpu")


def _instantiate_scheduler(cls, **params):
    """
    Construct scheduler with only supported kwargs.
    Then try to set optional fields on the instance/config if the ctor didn't take them.
    """
    sig = inspect.signature(cls.__init__)
    supported = {k: v for k, v in params.items() if k in sig.parameters}
    sched = cls(**supported)

    # post-init attempt for options that may not be in __init__ on older versions
    def _set_opt(name, value):
        if hasattr(sched, name):
            try:
                setattr(sched, name, value)
                return
            except Exception:
                pass
        cfg = getattr(sched, "config", None)
        if cfg is not None and hasattr(cfg, name):
            try:
                setattr(cfg, name, value)
            except Exception:
                pass

    for k in params:
        if k not in supported:
            _set_opt(k, params[k])

    return sched


class FlowMatchSigmasNode:
    """
    Produces a descending 1D tensor of SIGMAS for KSampler (Advanced).
    Use instead of BasicScheduler when you want FlowMatch schedules.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scheduler_type": (
                    ["flowmatch_euler", "flowmatch_heun"],
                    {"default": "flowmatch_euler"},
                ),
                # generation-time steps (match KSampler steps)
                "steps": ("INT", {"default": 30, "min": 1, "max": 200, "step": 1}),
                # training horizon / internal resolution (common default = 1000)
                "num_train_timesteps": ("INT", {"default": 1000, "min": 100, "max": 5000, "step": 50}),
                # model prediction type
                "prediction_type": (["epsilon", "v_prediction", "sample"], {"default": "epsilon"}),
                # These may or may not be accepted in __init__ depending on diffusers version;
                # we’ll set them post-init if needed.
                "timestep_spacing": (["leading", "trailing", "linspace"], {"default": "leading"}),
                "rescale_betas_zero_snr": (["false", "true"], {"default": "false"}),
            }
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "make_sigmas"
    CATEGORY = "sampling/schedulers"

    def make_sigmas(
        self,
        scheduler_type: str,
        steps: int,
        num_train_timesteps: int,
        prediction_type: str,
        timestep_spacing: str,
        rescale_betas_zero_snr: str,
    ):
        # Build parameter bag; _instantiate_scheduler will filter safely
        common = dict(
            num_train_timesteps=num_train_timesteps,
            prediction_type=prediction_type,
            timestep_spacing=timestep_spacing,  # may be set post-init on older versions
            rescale_betas_zero_snr=(rescale_betas_zero_snr == "true"),
        )

        if scheduler_type == "flowmatch_heun":
            scheduler = _instantiate_scheduler(FlowMatchHeunDiscreteScheduler, **common)
        else:
            scheduler = _instantiate_scheduler(FlowMatchEulerDiscreteScheduler, **common)

        # Construct the schedule for the requested number of steps
        scheduler.set_timesteps(steps)

        # Prefer native .sigmas when available
        sigmas = getattr(scheduler, "sigmas", None)
        if sigmas is None:
            # Fallback: derive sigmas (keeps node usable across versions)
            alphas_cumprod = getattr(scheduler, "alphas_cumprod", None)
            if alphas_cumprod is None:
                max_sigma, min_sigma = 1.0, 1e-4
                sigmas = torch.exp(torch.linspace(math.log(max_sigma), math.log(min_sigma), steps))
            else:
                t = scheduler.timesteps
                alphas = torch.sqrt(alphas_cumprod.to(torch.float32))[t.long()]
                sigmas = torch.sqrt(torch.clamp((1 - alphas**2) / (alphas**2), min=1e-12))

        dev = _device()
        sigmas = torch.as_tensor(sigmas, dtype=torch.float32, device=dev).flatten()

        # Ensure descending (high → low)
        if sigmas[0] < sigmas[-1]:
            sigmas = torch.flip(sigmas, dims=[0])

        return (sigmas,)


NODE_CLASS_MAPPINGS = {
    "FlowMatchSigmas": FlowMatchSigmasNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlowMatchSigmas": "FlowMatch → SIGMAS",
}
