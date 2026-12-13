"""Assemble frame_NNNN.png captures from viz_app into a GIF.

    viz_app --controller 3 --frames 480 --capture-every 2 --nudges 150,-330
    python tools/make_gif.py CAPTURE_DIR docs/figures/viz_demo.gif --fps 30 --width 900
"""
import argparse
import glob
import os

from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=900)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.frames_dir, "frame_*.png")))
    if not paths:
        raise SystemExit(f"no frame_*.png in {args.frames_dir}")
    frames = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        h = round(im.height * args.width / im.width)
        frames.append(im.resize((args.width, h), Image.LANCZOS).quantize(colors=128, method=Image.MEDIANCUT))
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=round(1000 / args.fps), loop=0, optimize=True)
    print(f"wrote {args.out}: {len(frames)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
