"""tv_girl.py - the embrace animation, drawn live in your terminal in colour letters.

Two people hold each other in the dark, one lit pink, one lit blue. They breathe together, her
head tips back a touch with each breath, the pink and blue light swell and fade in turn, and the
film grain shimmers. Loops every 20 seconds. Ctrl+C to stop.

    python tv_girl.py                     # uses assets/tv_girl.png
    python tv_girl.py path/to/picture.png

Needs: numpy, Pillow, and a terminal with true colour (iTerm2, VS Code, Windows Terminal, kitty...).
Make the window bigger (or the font smaller) for more detail."""
import math
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

DURATION = 20.0                                  # one loop, seconds
FPS = 20
TAU = 2 * math.pi
RAMP = " .'`,:;-~i!l+rcvxzXYUJCLQ0OZmwqpdbkhao#MW&8%B@$"   # dark -> dense
CROP = (0, 17, 1200, 1280)                       # the part of the picture that is shown
W, H = 720, 759                                  # working size of the picture (px)
BREATHS = 4                                      # four slow breaths in one loop
CHEST = (430.0, 640.0)                           # the breath swells out from here (px)
NECK = (470.0, 330.0)                            # her head tips round this point (px)
SUB = 3                                          # samples per letter, each way (smoother motion)
CHAR_ASPECT = 2.0                                # a terminal letter is about twice as tall as wide


def sample(img, x, y):
    """bilinear lookup of img at fractional pixel positions"""
    h, w = img.shape[:2]
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    at = lambda yy, xx: img[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]
    return (at(y0, x0) * (1 - fx) * (1 - fy) + at(y0, x0 + 1) * fx * (1 - fy)
            + at(y0 + 1, x0) * (1 - fx) * fy + at(y0 + 1, x0 + 1) * fx * fy)


def grid_size():
    """as many letters as fit the terminal, keeping the picture's shape"""
    tc, tr = shutil.get_terminal_size((100, 40))
    tr -= 1                                      # leave the last line free
    cols = tc
    rows = int(round(cols * H / W / CHAR_ASPECT))
    if rows > tr:
        rows = tr
        cols = int(round(rows * CHAR_ASPECT * W / H))
    return max(cols, 10), max(rows, 5)


class Scene:
    def __init__(self, path):
        src = Image.open(path).convert("RGB").crop(CROP).resize((W, H), Image.LANCZOS)
        self.img = np.asarray(src, float) / 255
        r, b = self.img[..., 0], self.img[..., 2]
        self.pink = np.clip((r - b) * 3, 0, 1)[..., None]      # where the pink light falls
        self.blue = np.clip((b - r) * 3, 0, 1)[..., None]      # and the blue
        self.size = None

    def resize(self, cols, rows):
        """the sample points (in picture px) for a grid of cols x rows letters"""
        self.size = (cols, rows)
        jj, ii = np.mgrid[0:rows * SUB, 0:cols * SUB]
        self.X = (ii + .5) * W / (cols * SUB)
        self.Y = (jj + .5) * H / (rows * SUB)
        # her head: the upper right part of the pink figure, which tilts with the breath
        self.head = np.clip(1 - np.hypot((self.X - 560) / 230, (self.Y - 250) / 190), 0, 1) ** .7
        rng = np.random.default_rng(29)
        self.grain = rng.random((24, rows, cols))
        self.jitter = rng.random((rows, cols)) - .5

    def frame(self, t):
        cols, rows = self.size
        X, Y = self.X, self.Y
        br = .5 - .5 * math.cos(TAU * BREATHS * t / DURATION)          # 0 = out, 1 = in
        # the breath: everything swells gently away from the chest
        sc = 1 + .011 * br
        ux = CHEST[0] + (X - CHEST[0]) / sc
        uy = CHEST[1] + (Y - CHEST[1]) / sc + 3.5 * br
        # her head tips back a little as she breathes in
        th = -.016 * br * self.head
        rx, ry = ux - NECK[0], uy - NECK[1]
        ux = NECK[0] + rx * np.cos(th) + ry * np.sin(th)
        uy = NECK[1] - rx * np.sin(th) + ry * np.cos(th)
        img = sample(self.img, ux - .5, uy - .5)
        # the two lights breathe in turn
        lp = .16 * math.sin(TAU * 2 * t / DURATION)
        pk = sample(self.pink, ux - .5, uy - .5)
        bl = sample(self.blue, ux - .5, uy - .5)
        img = img * (1 + lp * pk - lp * bl)
        # one letter per SUB x SUB block
        rgb = np.clip(img, 0, 1.2).reshape(rows, SUB, cols, SUB, 3).mean((1, 3))
        mx = rgb.max(-1)
        # film grain: a fixed set of grain frames, cycled
        g = self.grain[int(t * 12) % 24] - .5
        dens = .015 + .6 * np.clip(mx * 1.3 + .05 * g * (mx > .08), 0, 1) ** 1.05
        colour = np.clip(np.clip(rgb ** .75 * 1.4, 0, 1), 0, 1)
        # density -> letter
        top = len(RAMP) - 1
        idx = np.rint(np.clip(dens * 1.5, 0, 1) ** .6 * top + self.jitter * (dens > .05))
        idx = np.clip(idx, 0, top).astype(int)
        idx[dens < .03] = 0
        return idx, (colour * 255).astype(int)


def draw(idx, col):
    """one frame as a string of true-colour terminal escapes"""
    out = ["\x1b[H"]
    rows, cols = idx.shape
    for j in range(rows):
        last = None
        line = []
        for i in range(cols):
            c = RAMP[idx[j, i]]
            if c != " ":
                rgb = tuple(col[j, i])
                if rgb != last:
                    line.append("\x1b[38;2;%d;%d;%dm" % rgb)
                    last = rgb
            line.append(c)
        out.append("".join(line))
        out.append("\x1b[0m\n" if j < rows - 1 else "\x1b[0m")
    return "".join(out)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "assets", "tv_girl.png")
    scene = Scene(path)
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")                    # own screen, hide cursor
    try:
        start = time.time()
        while True:
            size = grid_size()
            if size != scene.size:
                scene.resize(*size)
                sys.stdout.write("\x1b[2J")
            t0 = time.time()
            idx, col = scene.frame((t0 - start) % DURATION)
            sys.stdout.write(draw(idx, col))
            sys.stdout.flush()
            time.sleep(max(0, 1 / FPS - (time.time() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")                 # back to normal
        sys.stdout.flush()


if __name__ == "__main__":
    main()
