"""DINOv2 conditioner key remap: transformers 4.x checkpoint -> 5.x model.

The shipped ``hunyuan3d-dit-v2-1/model.fp16.ckpt`` was saved against
transformers 4.x, where ``Dinov2Attention`` stores its projections as
``attention.query/key/value`` and the output projection as
``attention.output.dense``.  transformers 5.x renamed these to
``attention.q_proj/k_proj/v_proj`` and ``attention.o_proj`` (and dropped
the extra ``.attention.`` nesting level).  Loading the 4.x checkpoint
into a 5.x ``Dinov2Model`` therefore raises a state_dict key-mismatch
ImportError ("Missing key(s) ... q_proj.weight") and the img23d pipeline
503s at load.

Pinning transformers back to 4.x is not viable: every 4.x release
requires ``huggingface-hub<1.0``, while diffusers 0.43 / gradio 6.x /
kernels in this image require ``huggingface-hub>=1.32``.  So we keep the
modern stack and remap the keys instead.

The rename is a pure 1:1 relabel — every other key (norm1/norm2,
mlp.fc1/fc2, layer_scale*, embeddings, pooler, final layernorm) is
identical across the two versions, and the key count is unchanged (439).
Keys that don't match the 4.x attention pattern pass through untouched,
so this is a no-op on checkpoints that already use 5.x naming.

Applied by the Dockerfile (stage ``hunyuan-builder``) via
``apply_dinov2_remap.py`` after ``COPY vendors/Hunyuan3D-2``; see
``vendor_patches/apply_dinov2_remap.py``.
"""

from __future__ import annotations

from typing import Dict

# 4.x sub-path (after ``...encoder.layer.<i>.attention.``) -> 5.x sub-path.
_SUBPATH_MAP = {
    "attention.query": "q_proj",
    "attention.key": "k_proj",
    "attention.value": "v_proj",
    "output.dense": "o_proj",
}

_MARKER = ".attention."


def remap_dinov2_conditioner_keys(state_dict: Dict[str, object]) -> Dict[str, object]:
    """Return ``state_dict`` with 4.x DINOv2 attention keys relabeled to 5.x.

    Handles the full checkpoint key (including any ``main_image_encoder.model.``
    prefix) by locating the ``.attention.`` segment and rewriting only the
    sub-path that follows it.  Non-matching keys are passed through verbatim.
    """
    remapped: Dict[str, object] = {}
    for key, value in state_dict.items():
        new_key = key
        idx = key.find(_MARKER)
        if idx != -1:
            prefix = key[: idx + len(_MARKER)]
            rest = key[idx + len(_MARKER):]
            for old_sub, new_sub in _SUBPATH_MAP.items():
                if rest.startswith(old_sub + ".") or rest == old_sub:
                    new_key = prefix + new_sub + rest[len(old_sub):]
                    break
        remapped[new_key] = value
    return remapped