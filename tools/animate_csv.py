"""Replay a sim_cli CSV as an animation of the cart and links, with time plots.

Usage:
    python tools/animate_csv.py open_loop.csv [--speed 1.0] [--save out.gif]

Needs numpy and matplotlib (pillow for --save). Link lengths must match the
simulated parameters (defaults: l1 = 0.5 m, l2 = 0.75 m).
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--l1", type=float, default=0.5)
    ap.add_argument("--l2", type=float, default=0.75)
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier")
    ap.add_argument("--save", help="write a GIF instead of showing a window")
    args = ap.parse_args()

    d = np.genfromtxt(args.csv, delimiter=",", names=True)
    t, x, th1, th2, energy = d["t"], d["x"], d["th1"], d["th2"], d["energy"]

    # Absolute angles from vertical, positive leaning toward +x.
    j1x, j1y = x + args.l1 * np.sin(th1), args.l1 * np.cos(th1)
    tipx, tipy = j1x + args.l2 * np.sin(th2), j1y + args.l2 * np.cos(th2)

    fig = plt.figure(figsize=(11, 6))
    ax_anim = fig.add_subplot(1, 2, 1)
    ax_ang = fig.add_subplot(2, 2, 2)
    ax_en = fig.add_subplot(2, 2, 4, sharex=ax_ang)

    reach = args.l1 + args.l2
    ax_anim.set_xlim(min(x.min(), -1.0) - reach, max(x.max(), 1.0) + reach)
    ax_anim.set_ylim(-reach - 0.2, reach + 0.2)
    ax_anim.set_aspect("equal")
    ax_anim.axhline(0.0, color="0.6", lw=1)
    ax_anim.set_title("Double inverted pendulum (open loop)")
    cart_w, cart_h = 0.3, 0.12
    cart = plt.Rectangle((0, -cart_h / 2), cart_w, cart_h, fc="0.75", ec="0.3")
    ax_anim.add_patch(cart)
    (links,) = ax_anim.plot([], [], "-o", lw=4, color="tab:purple", mfc="white", ms=6)
    label = ax_anim.text(0.02, 0.95, "", transform=ax_anim.transAxes, va="top")

    ax_ang.plot(t, np.degrees(th1), label="θ1")
    ax_ang.plot(t, np.degrees(th2), label="θ2")
    ax_ang.set_ylabel("angle [deg]")
    ax_ang.legend(loc="upper right")
    ax_ang.grid(alpha=0.3)
    ax_en.plot(t, energy - energy[0])
    ax_en.set_ylabel("E − E0 [J]")
    ax_en.set_xlabel("t [s]")
    ax_en.grid(alpha=0.3)
    cursors = [a.axvline(0.0, color="k", lw=0.8) for a in (ax_ang, ax_en)]

    dt_log = float(t[1] - t[0])
    stride = max(1, int(round((1 / 30) * args.speed / dt_log)))  # ~30 fps
    frames = range(0, len(t), stride)

    def draw(i: int):
        cart.set_x(x[i] - cart_w / 2)
        links.set_data([x[i], j1x[i], tipx[i]], [0.0, j1y[i], tipy[i]])
        label.set_text(f"t = {t[i]:5.2f} s")
        for c in cursors:
            c.set_xdata([t[i], t[i]])
        return cart, links, label, *cursors

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / 30, blit=False)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, fps=30)
    else:
        plt.show()


if __name__ == "__main__":
    main()
