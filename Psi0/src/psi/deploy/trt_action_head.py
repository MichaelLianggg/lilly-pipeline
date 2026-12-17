"""TensorRT engine for the Psi-0 action head (the flow-matching denoiser, ~500M params).

The action head runs once per denoising step (8x per inference) and launches ~640 small CUDA
kernels each time; a TensorRT engine fuses them. The VLM backbone stays in PyTorch.

Build once per checkpoint and instruction length, on the machine that will run it (a TensorRT
engine only loads with the TensorRT version and GPU it was built with):

    cd ~/Psi0
    PYTHONPATH=src ~/Lly/Psi0/.venv-psi/bin/python -m psi.deploy.trt_action_head \\
        --run-dir <run dir> --ckpt-step 40000 \\
        --instruction "Pick up the roll of tape from the current table and place it on the other table"

This writes <run dir>/trt/action_head_ckpt<step>_seq<N>_trt<version>.plan and a .json next to it.
The engine has static shapes: batch 1, the checkpoint's action chunk, and a VLM sequence length N
that depends on the instruction's token count (the image size is fixed). --validate (on by default)
compares the engine with PyTorch on the same inputs and times both.

Needs `tensorrt` (10.x) and `onnx` in the environment; use the pip TensorRT that is installed in
the venv for both building and running, not the system trtexec (a different patch version).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

INPUT_NAMES = ["action_samples", "timestep", "views", "obs", "vlm_attn_mask"]
OUTPUT_NAME = "model_pred"


# ----------------------------------------------------------------------------------------------
# ONNX wrapper
# ----------------------------------------------------------------------------------------------
class ActionHeadONNX(torch.nn.Module):
    """Tensor-only interface to ActionTransformerModel.forward (no pooled projections, no traj2ds)."""

    def __init__(self, head: torch.nn.Module):
        super().__init__()
        self.head = head

    def forward(self, action_samples, timestep, views, obs, vlm_attn_mask):
        return self.head(
            hidden_states=None,
            timestep=timestep,
            pooled_projections=None,
            joint_attention_kwargs=dict(action_hidden_embeds=action_samples, views=views, obs=obs, traj2ds=None),
            vlm_attn_mask=vlm_attn_mask,
            return_dict=True,
        ).action


def export_tensors(inp: dict) -> tuple:
    """Inputs in the dtypes of the exported (fp32) graph; the mask stays bool."""
    return (
        inp["action_samples"].float().contiguous(),
        inp["timestep"].float().contiguous(),
        inp["views"].float().contiguous(),
        inp["obs"].float().contiguous(),
        inp["vlm_attn_mask"].contiguous(),
    )


def export_onnx(action_header: torch.nn.Module, example: dict, path: Path) -> None:
    head32 = copy.deepcopy(action_header).float().eval()
    with torch.no_grad():
        torch.onnx.export(
            ActionHeadONNX(head32).eval(),
            export_tensors(example),
            str(path),
            input_names=INPUT_NAMES,
            output_names=[OUTPUT_NAME],
            opset_version=18,
            dynamo=False,
        )
    del head32
    torch.cuda.empty_cache()


def build_engine(onnx_path: Path, plan_path: Path, bf16: bool = True, workspace_gb: int = 4) -> None:
    import tensorrt as trt

    log = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError("TensorRT could not parse %s:\n%s" % (onnx_path, errors))
    config = builder.create_builder_config()
    if bf16:
        config.set_flag(trt.BuilderFlag.BF16)
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    plan_path.write_bytes(bytes(plan))


# ----------------------------------------------------------------------------------------------
# Runtime
# ----------------------------------------------------------------------------------------------
class TRTActionHead:
    """Runs a built engine on torch CUDA tensors, on the current torch stream."""

    def __init__(self, plan_path: str | Path, device: torch.device | str = "cuda:0"):
        import tensorrt as trt

        self.trt = trt
        self.device = torch.device(device)
        self._log = trt.Logger(trt.Logger.WARNING)
        self.engine = trt.Runtime(self._log).deserialize_cuda_engine(Path(plan_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(
                "could not load %s (built with another TensorRT version or GPU?)" % plan_path
            )
        self.context = self.engine.create_execution_context()
        self._torch_dtype = {
            trt.bool: torch.bool, trt.float32: torch.float32, trt.float16: torch.float16,
            trt.bfloat16: torch.bfloat16, trt.int32: torch.int32, trt.int64: torch.int64,
        }
        self.input_shapes = {n: tuple(self.engine.get_tensor_shape(n)) for n in INPUT_NAMES}
        self.seq_len = self.input_shapes["views"][2]
        out_dtype = self._torch_dtype[self.engine.get_tensor_dtype(OUTPUT_NAME)]
        self._out = torch.empty(tuple(self.engine.get_tensor_shape(OUTPUT_NAME)), dtype=out_dtype, device=self.device)

    def accepts(self, **inputs: torch.Tensor) -> bool:
        """True if every given input has the engine's shape."""
        return all(tuple(t.shape) == self.input_shapes[name] for name, t in inputs.items())

    def __call__(self, action_samples, timestep, views, obs, vlm_attn_mask) -> torch.Tensor:
        keep = []  # keep converted inputs alive until the engine has run
        for name, t in zip(INPUT_NAMES, export_tensors(dict(action_samples=action_samples, timestep=timestep,
                                                            views=views, obs=obs, vlm_attn_mask=vlm_attn_mask))):
            if tuple(t.shape) != self.input_shapes[name]:
                raise ValueError("%s has shape %s, the engine was built for %s"
                                 % (name, tuple(t.shape), self.input_shapes[name]))
            want = self._torch_dtype[self.engine.get_tensor_dtype(name)]
            t = t.to(want) if t.dtype != want else t
            keep.append(t)
            self.context.set_tensor_address(name, t.data_ptr())
        self.context.set_tensor_address(OUTPUT_NAME, self._out.data_ptr())
        if not self.context.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return self._out.clone()


# ----------------------------------------------------------------------------------------------
# Helpers to drive the real model
# ----------------------------------------------------------------------------------------------
def make_obs(server, instruction: str, seed: int) -> dict:
    """A parsed observation (random image and state; the shapes match a real one)."""
    rng = np.random.default_rng(seed)
    return server._parse_obs_payload({
        "image": {"observation.images.egocentric": rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)},
        "state": {"states": rng.normal(0, 0.3, server.launch_cfg.model.odim).astype(np.float32)},
        "gt_action": None, "dataset_name": None, "instruction": instruction,
        "history": None, "condition": None, "timestamp": None,
    })


def predict(model, obs: dict, seed: int, steps: int = 8) -> torch.Tensor:
    """One train-time-RTC inference as serve_psi0_sonic.py runs it (zero previous chunk)."""
    dev = model.device
    torch.manual_seed(seed)
    H, Da = model.action_horizon, model.action_dim
    return model.predict_action_with_training_rtc_flow(
        observations=obs["imgs"], states=torch.from_numpy(obs["obs"]).to(dev), traj2ds=None,
        instructions=obs["text_instructions"], num_inference_steps=steps,
        prev_actions=torch.zeros(1, H, Da, device=dev), inference_delay=7, max_delay=8,
        pooled_projections=obs.get("pooled_projections"),
    )[0].float()


def capture_calls(model, obs: dict, seed: int) -> tuple[list, torch.Tensor]:
    """Run one inference and record the action head's inputs and outputs at every step."""
    orig = model.action_header.forward
    calls = []

    def hook(*a, **k):
        jk = k["joint_attention_kwargs"]
        inp = dict(action_samples=jk["action_hidden_embeds"].detach().clone(), timestep=k["timestep"].detach().clone(),
                   views=jk["views"].detach().clone(), obs=jk["obs"].detach().clone(),
                   vlm_attn_mask=k["vlm_attn_mask"].detach().clone())
        out = orig(*a, **k)
        calls.append((inp, out.action.detach().float().clone()))
        return out

    model.action_header.forward = hook
    try:
        chunk = predict(model, obs, seed)
    finally:
        model.action_header.forward = orig
    return calls, chunk


class _HeadOutput:
    def __init__(self, action):
        self.action = action


def use_engine(model, engine: TRTActionHead, on_fallback=None):
    """Route model.action_header calls through the engine; returns a function that restores PyTorch.

    Calls whose inputs do not have the engine's shapes run in PyTorch. That is expected for the
    non-RTC predict_action (warm-up and first chunk), whose timestep is (B,) instead of (B, H).
    on_fallback(views_shape) is called the first time an RTC call is rejected only because the VLM
    sequence length differs (another instruction length).
    """
    orig = model.action_header.forward
    warned = [False]

    def forward(*a, **k):
        jk = k["joint_attention_kwargs"]
        inputs = dict(action_samples=jk["action_hidden_embeds"], timestep=k["timestep"], views=jk["views"],
                      obs=jk["obs"], vlm_attn_mask=k["vlm_attn_mask"])
        if not engine.accepts(**inputs):
            others_fit = engine.accepts(**{n: t for n, t in inputs.items() if n not in ("views", "vlm_attn_mask")})
            if others_fit and on_fallback is not None and not warned[0]:
                warned[0] = True
                on_fallback(tuple(jk["views"].shape))
            return orig(*a, **k)
        return _HeadOutput(engine(**inputs))

    model.action_header.forward = forward
    return lambda: setattr(model.action_header, "forward", orig)


def engine_problems(plan_path: str | Path, engine: TRTActionHead, action_horizon: int, action_dim: int,
                    odim: int, run_dir=None, ckpt_step=None) -> list[str]:
    """Reasons this engine must not be used with this model (empty list = fine).

    An engine built from another checkpoint would run without error and produce wrong actions, so
    the .json written at build time is checked, and the engine's action/state shapes must match.
    """
    problems = []
    want_actions = (1, action_horizon, action_dim)
    if engine.input_shapes["action_samples"] != want_actions:
        problems.append("engine action shape %s != model %s" % (engine.input_shapes["action_samples"], want_actions))
    if engine.input_shapes["obs"][-1] != odim:
        problems.append("engine state dim %s != model %s" % (engine.input_shapes["obs"][-1], odim))
    meta_path = Path(plan_path).with_suffix(".json")
    if not meta_path.exists():
        problems.append("%s is missing, so the engine's checkpoint cannot be checked" % meta_path.name)
        return problems
    meta = json.loads(meta_path.read_text())
    if ckpt_step is not None and meta.get("ckpt_step") != ckpt_step:
        problems.append("engine built from checkpoint step %s, serving step %s" % (meta.get("ckpt_step"), ckpt_step))
    if run_dir is not None and Path(meta.get("checkpoint", "")).resolve() != Path(run_dir).resolve():
        problems.append("engine built from %s, serving %s" % (meta.get("checkpoint"), run_dir))
    return problems


def _median_ms(fn, n: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def validate(server, engine: TRTActionHead, instruction: str, n_obs: int = 6) -> dict:
    """Compare the engine with PyTorch (bf16 action head) on the same inputs and noise, and time both."""
    model = server.model
    obs_list = [make_obs(server, instruction, seed=100 + i) for i in range(n_obs)]
    step_diff, chunk_diff, seed_diff = [], [], []
    for i, obs in enumerate(obs_list):
        calls, ref_chunk = capture_calls(model, obs, seed=i)
        for inp, ref in calls:
            out = engine(inp["action_samples"], inp["timestep"], inp["views"], inp["obs"], inp["vlm_attn_mask"])
            step_diff.append((out.float() - ref).abs().mean().item())
        restore = use_engine(model, engine)
        try:
            trt_chunk = predict(model, obs, seed=i)
        finally:
            restore()
        chunk_diff.append((trt_chunk - ref_chunk).abs().cpu().numpy().ravel())
        seed_diff.append((predict(model, obs, seed=1000 + i) - ref_chunk).abs().cpu().numpy().ravel())
    chunk_diff, seed_diff = np.concatenate(chunk_diff), np.concatenate(seed_diff)

    obs = obs_list[0]
    calls, _ = capture_calls(model, obs, seed=0)

    def torch_steps():
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for inp, _ in calls:
                model.action_header(hidden_states=None, timestep=inp["timestep"], pooled_projections=None,
                                    joint_attention_kwargs=dict(action_hidden_embeds=inp["action_samples"],
                                                                views=inp["views"], obs=inp["obs"], traj2ds=None),
                                    vlm_attn_mask=inp["vlm_attn_mask"], return_dict=True)

    def trt_steps():
        for inp, _ in calls:
            engine(inp["action_samples"], inp["timestep"], inp["views"], inp["obs"], inp["vlm_attn_mask"])

    # Interleave PyTorch and TensorRT runs: on Thor the GPU clock follows the load (nvhost_podgov),
    # so timing one variant after the other skews the comparison by tens of ms.
    def trt_predict():
        restore = use_engine(model, engine)
        try:
            predict(model, obs, seed=0)
        finally:
            restore()

    timings = {"head_pt": [], "head_trt": [], "full_pt": [], "full_trt": []}
    fns = {"head_pt": torch_steps, "head_trt": trt_steps,
           "full_pt": lambda: predict(model, obs, seed=0), "full_trt": trt_predict}
    for fn in fns.values():
        fn()  # warm-up
    for _ in range(12):
        for key, fn in fns.items():
            timings[key].append(_median_ms(fn, n=1, warmup=0))
    head_pt, head_trt, full_pt, full_trt = (float(np.median(timings[k])) for k in ("head_pt", "head_trt", "full_pt", "full_trt"))

    def stats(x):
        return dict(mean=float(x.mean()), p99=float(np.percentile(x, 99)), max=float(x.max()),
                    frac_over_0_1=float((x > 0.1).mean()))

    return dict(
        observations=n_obs,
        per_step_mean_abs_diff=float(np.mean(step_diff)),
        chunk_trt_vs_pytorch=stats(chunk_diff),
        chunk_pytorch_other_seed=stats(seed_diff),
        latency_ms=dict(action_head_8_steps_pytorch=head_pt, action_head_8_steps_trt=head_trt,
                        inference_pytorch=full_pt, inference_trt=full_trt),
    )


def print_report(r: dict) -> None:
    a, s, l = r["chunk_trt_vs_pytorch"], r["chunk_pytorch_other_seed"], r["latency_ms"]
    print("\n== Validation over %d observations (normalized actions in [-1, 1])" % r["observations"])
    print("  per-step action-head output, mean |TRT - PyTorch|: %.4f" % r["per_step_mean_abs_diff"])
    print("  final chunk, TRT vs PyTorch, same noise : mean %.4f | p99 %.3f | max %.3f | >0.1: %.2f%%"
          % (a["mean"], a["p99"], a["max"], 100 * a["frac_over_0_1"]))
    print("  final chunk, PyTorch with another seed  : mean %.4f | p99 %.3f | max %.3f | >0.1: %.2f%%  (for scale)"
          % (s["mean"], s["p99"], s["max"], 100 * s["frac_over_0_1"]))
    print("== Latency (median, Thor as it is now)")
    print("  action head, 8 steps : PyTorch bf16 %6.1f ms -> TensorRT %6.1f ms"
          % (l["action_head_8_steps_pytorch"], l["action_head_8_steps_trt"]))
    print("  whole model inference: PyTorch bf16 %6.1f ms -> TensorRT %6.1f ms"
          % (l["inference_pytorch"], l["inference_trt"]))


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Build (and validate) a TensorRT engine for the Psi-0 action head")
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--ckpt-step", required=True, type=int)
    p.add_argument("--instruction", required=True, help="the task text you will deploy with (sets the sequence length)")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <run dir>/trt")
    p.add_argument("--force", action="store_true", help="rebuild even if the engine exists")
    p.add_argument("--keep-onnx", action="store_true", help="keep the ~2 GB intermediate ONNX file")
    p.add_argument("--no-validate", action="store_true")
    p.add_argument("--validate-obs", type=int, default=6)
    args = p.parse_args()

    import tensorrt as trt
    from psi.deploy import serve_psi0_sonic as S

    server = S.Server("psi", args.run_dir, args.ckpt_step, "cuda:0", True, 30, action_head_bf16=True)
    model = server.model
    obs = make_obs(server, args.instruction, seed=0)
    calls, _ = capture_calls(model, obs, seed=0)
    example = calls[0][0]
    seq_len = example["views"].shape[2]

    out_dir = args.out_dir or (args.run_dir / "trt")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "action_head_ckpt%d_seq%d_trt%s" % (args.ckpt_step, seq_len, trt.__version__)
    plan, meta, onnx_path = out_dir / (stem + ".plan"), out_dir / (stem + ".json"), out_dir / (stem + ".onnx")
    print("VLM sequence length for this instruction: %d -> engine %s" % (seq_len, plan))

    if plan.exists() and not args.force:
        print("engine exists (use --force to rebuild)")
    else:
        t0 = time.time()
        export_onnx(model.action_header, example, onnx_path)
        print("ONNX export: %.0f s" % (time.time() - t0))
        t0 = time.time()
        build_engine(onnx_path, plan)
        print("engine build: %.0f s, %.0f MB" % (time.time() - t0, plan.stat().st_size / 1e6))
        if not args.keep_onnx:
            for f in out_dir.glob(stem + ".onnx*"):
                f.unlink()
        meta.write_text(json.dumps(dict(
            tensorrt=trt.__version__, gpu=torch.cuda.get_device_name(0), checkpoint=str(args.run_dir),
            ckpt_step=args.ckpt_step, instruction=args.instruction, seq_len=int(seq_len),
            input_shapes={k: list(v.shape) for k, v in example.items()}, precision="bf16",
            built=time.strftime("%Y-%m-%d %H:%M:%S"),
        ), indent=2))

    engine = TRTActionHead(plan)
    if not args.no_validate:
        report = validate(server, engine, args.instruction, n_obs=args.validate_obs)
        print_report(report)
        data = json.loads(meta.read_text()) if meta.exists() else {}
        data["validation"] = report
        meta.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
