"""First-principles In-Place Test-Time Training (In-Place-TTT) on MLP down_proj layers.

Implements the core mechanism of ByteDance-Seed/In-Place-TTT for single-GPU experiments:
treat selected transformer blocks' final MLP `down_proj` matrices as temporary fast weights,
adapt them via Next-Token Prediction (NTP) gradient descent on reference author prose at
test time, generate, and cleanly restore the original weights afterward.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class InPlaceTTTConfig:
    """Configuration for test-time fast-weight updates on MLP down_proj layers."""

    layer_stride: int = 6
    include_last_layer: bool = True
    inner_steps: int = 8
    ttt_lr: float = 1.5e-4
    max_grad_norm: float = 1.0
    max_context_tokens: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def gentle_ttt_sweep_configs(
    steps: tuple[int, ...] = (1, 2, 3),
    ttt_lr: float = 5e-5,
) -> list[InPlaceTTTConfig]:
    """Build low-step, low-LR In-Place-TTT configs to prevent v0.1 chunk memorization."""
    if not steps or any(s <= 0 for s in steps):
        raise ValueError("All TTT sweep step counts must be positive integers.")
    return [InPlaceTTTConfig(inner_steps=s, ttt_lr=ttt_lr) for s in steps]


def select_ttt_layer_indices(
    num_layers: int,
    *,
    stride: int = 6,
    include_last: bool = True,
) -> list[int]:
    """Deterministically choose sparse transformer layer indices for fast-weight updates."""
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")

    indices = list(range(0, num_layers, stride))
    if include_last and (num_layers - 1) not in indices:
        indices.append(num_layers - 1)
    return indices


class InPlaceTTTAdapter:
    """Temporarily adapts selected `mlp.down_proj` matrices via NTP gradient descent."""

    def __init__(self, model: Any, config: InPlaceTTTConfig | None = None) -> None:
        self.model = model
        self.config = config or InPlaceTTTConfig()
        self._layers = self._locate_decoder_layers(model)
        self.target_indices = select_ttt_layer_indices(
            len(self._layers),
            stride=self.config.layer_stride,
            include_last=self.config.include_last_layer,
        )
        self._saved_weights: dict[int, Any] = {}
        self._is_adapted = False

    @staticmethod
    def _locate_decoder_layers(model: Any) -> Any:
        # Standard Qwen3 / Llama Hugging Face CausalLM hierarchy: model.model.layers
        if hasattr(model, "model") and hasattr(model.model, "layers"):
            return model.model.layers
        raise AttributeError("Expected Hugging Face causal LM with `model.model.layers`")

    def snapshot_weights(self) -> None:
        """Clone original target `mlp.down_proj.weight` tensors to CPU RAM for exact restore."""
        if self._saved_weights:
            return
        for idx in self.target_indices:
            weight = self._layers[idx].mlp.down_proj.weight
            self._saved_weights[idx] = weight.detach().cpu().clone()

    def adapt(self, tokenizer: Any, reference_texts: list[str]) -> dict[str, Any]:
        """Run inner NTP gradient descent strictly on target `mlp.down_proj` matrices."""
        import torch

        self.snapshot_weights()
        device = next(self.model.parameters()).device
        use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

        # Freeze entire model except target MLP down_proj matrices.
        for param in self.model.parameters():
            param.requires_grad_(False)

        orig_dtypes: dict[int, Any] = {}
        fast_params = []
        for idx in self.target_indices:
            layer_proj = self._layers[idx].mlp.down_proj
            orig_dtypes[idx] = layer_proj.weight.dtype
            # Keep fp32 master weights on T4 (fp16) to avoid gradient underflow/NaN.
            if not use_bf16 and layer_proj.weight.dtype == torch.float16:
                layer_proj.to(torch.float32)
            param = layer_proj.weight
            param.requires_grad_(True)
            fast_params.append(param)

        combined = "\n\n".join(reference_texts)
        max_toks = (
            self.config.max_context_tokens if use_bf16 else min(self.config.max_context_tokens, 512)
        )
        encoded = tokenizer(
            combined,
            return_tensors="pt",
            truncation=True,
            max_length=max_toks,
        )
        input_ids = encoded["input_ids"].to(device)

        optimizer = torch.optim.AdamW(fast_params, lr=self.config.ttt_lr, weight_decay=0.0)
        prev_use_cache = getattr(self.model.config, "use_cache", True)
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False
        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if hasattr(self.model, "enable_input_require_grads"):
            self.model.enable_input_require_grads()
        self.model.train()
        losses: list[float] = []

        try:
            for _ in range(self.config.inner_steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=torch.cuda.is_available()):
                    outputs = self.model(input_ids=input_ids, labels=input_ids)
                    loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fast_params, self.config.max_grad_norm)
                optimizer.step()
                losses.append(round(float(loss.detach().item()), 4))
        finally:
            if hasattr(self.model, "disable_input_require_grads"):
                self.model.disable_input_require_grads()
            if hasattr(self.model, "gradient_checkpointing_disable"):
                self.model.gradient_checkpointing_disable()
            self.model.eval()
            if hasattr(self.model, "config"):
                self.model.config.use_cache = prev_use_cache
            for idx in self.target_indices:
                layer_proj = self._layers[idx].mlp.down_proj
                if layer_proj.weight.dtype != orig_dtypes[idx]:
                    layer_proj.to(orig_dtypes[idx])
                layer_proj.weight.requires_grad_(False)

        self._is_adapted = True
        return {
            "target_layers": self.target_indices,
            "fast_param_count": sum(int(p.numel()) for p in fast_params),
            "context_tokens": int(input_ids.shape[1]),
            "inner_losses": losses,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
        }

    def restore(self) -> None:
        """Restore every modified `mlp.down_proj.weight` back to its exact pre-TTT tensor."""
        import torch

        if not self._saved_weights:
            return
        with torch.no_grad():
            for idx, cpu_tensor in self._saved_weights.items():
                target = self._layers[idx].mlp.down_proj.weight
                target.copy_(cpu_tensor.to(device=target.device, dtype=target.dtype))
        self._is_adapted = False
