"""Two planted cues that can each encode a binary label.

Cue A ("watermark"): a fixed +/-1 checkerboard pattern added to all three
colour channels of the top-left 8 x 8 block. The sign encodes the label.

Cue B ("tint"): a two-tone colour shift of the bottom-right 8 x 8 block. One
half of the block is pushed towards red and the other half towards blue;
which half gets which colour encodes the label. The cue is a low-frequency
change in hue only: the red and blue shifts cancel in the channel sum.

Both effective regions cover 64 of the 1024 pixels (6.25% each), so a method
that spreads attribution uniformly gives each cue the same share.
"""
import torch

SIZE = 32
A_ROWS, A_COLS = slice(0, 8), slice(0, 8)
B_ROWS, B_COLS = slice(24, 32), slice(24, 32)


def region_masks(device="cpu"):
    """Boolean masks (32 x 32) of the two effective regions."""
    m_a = torch.zeros(SIZE, SIZE, dtype=torch.bool, device=device)
    m_b = torch.zeros(SIZE, SIZE, dtype=torch.bool, device=device)
    m_a[A_ROWS, A_COLS] = True
    m_b[B_ROWS, B_COLS] = True
    return m_a, m_b


def checkerboard(device="cpu"):
    i = torch.arange(8, device=device)
    return ((((i[:, None] // 2) + (i[None, :] // 2)) % 2) * 2 - 1).float()


def two_tone(device="cpu"):
    """+1 on the left four columns of the block, -1 on the right four."""
    t = torch.ones(8, 8, device=device)
    t[:, 4:] = -1.0
    return t


def apply_cues(clean, a, b, amp_a, amp_b):
    """Plant the cues into a batch of clean images.

    clean : N x 3 x 32 x 32 float tensor in [0, 1]
    a, b  : length-N tensors in {0, 1} with the label that cue A / cue B
            should encode, or None to leave that region untouched
    amp_a, amp_b : cue amplitudes on the [0, 1] pixel scale
    """
    x = clean.clone()
    if a is not None and amp_a > 0:
        s = (2.0 * a.float() - 1.0).view(-1, 1, 1, 1)
        x[:, :, A_ROWS, A_COLS] += s * amp_a * checkerboard(x.device)
    if b is not None and amp_b > 0:
        s = (2.0 * b.float() - 1.0).view(-1, 1, 1) * two_tone(x.device)
        x[:, 0, B_ROWS, B_COLS] += s * amp_b
        x[:, 2, B_ROWS, B_COLS] -= s * amp_b
    return x.clamp_(0.0, 1.0)
