"""Wire the DINOv2 key remap into the vendored Hunyuan3D-2 pipelines.py.

Run inside the ``hunyuan-builder`` image stage after
``COPY vendors/Hunyuan3D-2 /opt/hunyuan3d``.  It:

  1. copies ``dinov2_key_remap.py`` (sibling of this file) into
     ``/opt/hunyuan3d/hy3dgen/shapegen/dinov2_key_remap.py`` so it is
     importable as ``hy3dgen.shapegen.dinov2_key_remap``;
  2. rewrites the conditioner load site in
     ``hy3dgen/shapegen/pipelines.py`` from

         conditioner.load_state_dict(ckpt['conditioner'])

     to

         conditioner.load_state_dict(
             remap_dinov2_conditioner_keys(ckpt['conditioner'])
         )

     and adds the matching import.

The patch is idempotent: if the call site already references
``remap_dinov2_conditioner_keys`` it is left alone, so re-running the
build (or running this against an already-patched tree) is safe.

Why a script instead of editing the submodule: ``vendors/Hunyuan3D-2``
is a git submodule pinned to Tencent's upstream (detached HEAD), which
we cannot push to.  A CI checkout therefore never sees local submodule
edits, so the patch has to be applied to the copied tree at image-build
time — the same pattern the Dockerfile already uses for the P3-SAM /
XPart ``sed -i`` patches.
"""

from __future__ import annotations

import os
import shutil
import sys

HUNYUAN_ROOT = os.environ.get("HUNYUAN_ROOT", "/opt/hunyuan3d")
SHAPEGEN_DIR = os.path.join(HUNYUAN_ROOT, "hy3dgen", "shapegen")
PIPELINES_PY = os.path.join(SHAPEGEN_DIR, "pipelines.py")
REMAPPY_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dinov2_key_remap.py")
REMAPPY_DST = os.path.join(SHAPEGEN_DIR, "dinov2_key_remap.py")

OLD_CALL = "conditioner.load_state_dict(ckpt['conditioner'])"
NEW_CALL = (
    "conditioner.load_state_dict(\n"
    "                remap_dinov2_conditioner_keys(ckpt['conditioner'])\n"
    "            )"
)
IMPORT_ANCHOR = "from .utils import logger, synchronize_timer, smart_load_model"
IMPORT_LINE = "from .dinov2_key_remap import remap_dinov2_conditioner_keys"


def main() -> int:
    if not os.path.isfile(PIPELINES_PY):
        print(f"[dinov2-remap] ERROR: {PIPELINES_PY} not found", file=sys.stderr)
        return 1
    if not os.path.isfile(REMAPPY_SRC):
        print(f"[dinov2-remap] ERROR: {REMAPPY_SRC} not found", file=sys.stderr)
        return 1

    # 1. copy the remap module into the package
    shutil.copyfile(REMAPPY_SRC, REMAPPY_DST)
    print(f"[dinov2-remap] copied remap module -> {REMAPPY_DST}")

    with open(PIPELINES_PY, "r", encoding="utf-8") as fh:
        src = fh.read()

    if "remap_dinov2_conditioner_keys" in src:
        print("[dinov2-remap] pipelines.py already patched; nothing to do")
        return 0

    if OLD_CALL not in src:
        print(
            f"[dinov2-remap] ERROR: expected call site not found in {PIPELINES_PY}:\n"
            f"    {OLD_CALL!r}\n"
            "The vendored Hunyuan3D-2 may have changed; update this patch.",
            file=sys.stderr,
        )
        return 1

    if IMPORT_ANCHOR not in src:
        print(
            f"[dinov2-remap] ERROR: import anchor not found in {PIPELINES_PY}:\n"
            f"    {IMPORT_ANCHOR!r}",
            file=sys.stderr,
        )
        return 1

    src = src.replace(OLD_CALL, NEW_CALL, 1)
    src = src.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + "\n" + IMPORT_LINE, 1)

    with open(PIPELINES_PY, "w", encoding="utf-8") as fh:
        fh.write(src)
    print(f"[dinov2-remap] patched {PIPELINES_PY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())