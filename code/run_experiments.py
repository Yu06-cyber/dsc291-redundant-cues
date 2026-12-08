"""Redundant cues: which cue does a model use, and do attributions say so?

For every condition and seed this script
  1. reassigns binary labels at random, so image content carries no label
     information (the construction of Zhou et al., 2022),
  2. plants two cues (watermark A, tint B) according to the condition,
  3. trains a small ResNet from scratch,
  4. measures by intervention how much the model's output depends on each cue,
  5. computes seven attribution maps and records how they split their mass
     between cue A, cue B and the rest of the image.

One JSON file (summary numbers) and one NPZ file (per-image numbers) are
written per run into <out>/runs/, so the sweep can be resumed or parallelised.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from attribution import METHODS, all_attributions
from cues import apply_cues, region_masks
from data import download_cifar10, load_cifar10, synthetic_images
from model import margin, predict, train_model

RATIOS = [1, 2, 2.83, 4, 5.66, 8, 11.3, 16, 32]


def build_conditions(amp_b, ratios, control_ratio):
    """name -> (amp_a, amp_b, rule for cue A, rule for cue B).

    The tint amplitude amp_b is fixed and the watermark amplitude is
    amp_a = amp_b / ratio, so a larger ratio means a relatively stronger cue B.

    rule 'label'  : the cue encodes the (reassigned) label
    rule 'random' : the cue is present but independent of the label
    """
    conds = {}
    for r in ratios:
        conds[f"redundant_r{r:g}"] = (amp_b / r, amp_b, "label", "label")
    conds["control_A"] = (amp_b / control_ratio, amp_b, "label", "random")
    conds["control_B"] = (amp_b / control_ratio, amp_b, "random", "label")
    return conds


def cue_values(y, rule, gen):
    if rule == "label":
        return y.clone()
    return torch.randint(0, 2, y.shape, generator=gen)


def accuracy(model, x, y):
    return (predict(model, x).argmax(1) == y).float().mean().item()


def run_one(name, cond, seed, train_clean, test_clean, args, device):
    amp_a, amp_b, rule_a, rule_b = cond
    gen = torch.Generator().manual_seed(100_003 * seed + 17)

    # ---- data: random labels, cues planted according to the condition ----
    y_tr = torch.randint(0, 2, (train_clean.shape[0],), generator=gen)
    a_tr, b_tr = cue_values(y_tr, rule_a, gen), cue_values(y_tr, rule_b, gen)
    y_te = torch.randint(0, 2, (test_clean.shape[0],), generator=gen)
    a_te, b_te = cue_values(y_te, rule_a, gen), cue_values(y_te, rule_b, gen)

    to = lambda t: t.to(device)
    x_tr = apply_cues(to(train_clean), to(a_tr), to(b_tr), amp_a, amp_b)
    y_tr, y_te, a_te, b_te = to(y_tr), to(y_te), to(a_te), to(b_te)
    clean = to(test_clean)

    t0 = time.time()
    model = train_model(x_tr, y_tr, seed=seed, epochs=args.epochs)
    train_time = time.time() - t0

    # ---- behaviour under interventions on the cues -----------------------
    plant = lambda a, b: apply_cues(clean, a, b, amp_a, amp_b)
    x_te = plant(a_te, b_te)                       # test set from the training distribution
    res = {
        "condition": name, "seed": seed, "amp_a": amp_a, "amp_b": amp_b,
        "rule_a": rule_a, "rule_b": rule_b, "train_time_s": round(train_time, 1),
        "acc_test": accuracy(model, x_te, y_te),
        "acc_train": accuracy(model, x_tr, y_tr),
        # both cues set to the label, one cue removed, both removed
        "acc_A_only": accuracy(model, plant(y_te, None), y_te),
        "acc_B_only": accuracy(model, plant(None, y_te), y_te),
        "acc_no_cue": accuracy(model, clean, y_te),
        # cue conflict: A says y, B says 1 - y. Fraction of predictions that follow A / B
        "conflict_follow_A": accuracy(model, plant(y_te, 1 - y_te), y_te),
        "conflict_follow_B": accuracy(model, plant(1 - y_te, y_te), y_te),
    }

    # ---- per-image reliance: two-player Shapley value of the margin ------
    n = args.n_attr
    sl = slice(0, n)
    y, a, b = y_te[sl], a_te[sl], b_te[sl]
    c = clean[sl]
    plant_n = lambda aa, bb: apply_cues(c, aa, bb, amp_a, amp_b)
    with torch.no_grad():
        v_ab = margin(model, plant_n(a, b), y)            # both cues at their actual value
        v_a = margin(model, plant_n(a, 1 - b), y)         # cue B flipped
        v_b = margin(model, plant_n(1 - a, b), y)         # cue A flipped
        v_0 = margin(model, plant_n(1 - a, 1 - b), y)     # both flipped
    phi_a = 0.5 * ((v_a - v_0) + (v_ab - v_b))
    phi_b = 0.5 * ((v_b - v_0) + (v_ab - v_a))
    rel_b = phi_b.abs() / (phi_a.abs() + phi_b.abs() + 1e-12)
    res["reliance_B"] = rel_b.mean().item()
    res["phi_A_mean"] = phi_a.mean().item()
    res["phi_B_mean"] = phi_b.mean().item()
    res["margin_mean"] = v_ab.mean().item()

    # ---- attributions on inputs from the training distribution -----------
    x = plant_n(a, b)
    target = predict(model, x).argmax(1)             # explain the predicted class
    background = x_te[n:n + 500]
    m_a, m_b = region_masks(device)
    maps = all_attributions(model, x, target, background, seed=seed)
    per_image = {"reliance_B": rel_b.cpu().numpy(), "phi_A": phi_a.cpu().numpy(), "phi_B": phi_b.cpu().numpy()}
    res["methods"] = {}
    for meth in METHODS:
        mp = maps[meth].detach().float()
        total = mp.sum(dim=(1, 2)) + 1e-12
        in_a = (mp * m_a).sum(dim=(1, 2))
        in_b = (mp * m_b).sum(dim=(1, 2))
        share_b = in_b / (in_a + in_b + 1e-12)
        res["methods"][meth] = {
            "share_B": share_b.mean().item(),            # split between the two cues
            "attr_A": (in_a / total).mean().item(),      # Attr% in region A
            "attr_B": (in_b / total).mean().item(),      # Attr% in region B
            "attr_union": ((in_a + in_b) / total).mean().item(),
        }
        key = meth.replace(" ", "_")
        per_image[f"share_B__{key}"] = share_b.cpu().numpy()
        per_image[f"attr_A__{key}"] = (in_a / total).cpu().numpy()
        per_image[f"attr_B__{key}"] = (in_b / total).cpu().numpy()
        if seed == 0:                                     # keep a few maps for the figures
            per_image[f"maps__{key}"] = mp[:8].cpu().numpy()
    if seed == 0:
        per_image["example_images"] = x[:8].cpu().numpy()
        per_image["example_labels"] = y[:8].cpu().numpy()
    return res, per_image


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--amp-b", type=float, default=0.2, help="amplitude of the tint cue (fixed)")
    p.add_argument("--ratios", type=float, nargs="+", default=RATIOS, help="amp_b / amp_a for the redundant conditions")
    p.add_argument("--control-ratio", type=float, default=4.0, help="amp_b / amp_a in the two control conditions")
    p.add_argument("--conditions", nargs="+", default=None, help="subset of condition names (default: all)")
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
    p.add_argument("--n-train", type=int, default=10000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--n-attr", type=int, default=256, help="test images that are explained")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--device", default="auto")
    p.add_argument("--synthetic", action="store_true", help="smoke test on synthetic images, no download")
    args = p.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    if args.synthetic:
        train_u8, test_u8 = synthetic_images(args.n_train, 1), synthetic_images(args.n_test, 2)
    else:
        download_cifar10(args.data_root)
        train_u8, test_u8 = load_cifar10(args.data_root)
        rng = np.random.default_rng(0)                    # one fixed subset of images for every run
        train_u8 = train_u8[rng.permutation(len(train_u8))[:args.n_train]]
        test_u8 = test_u8[rng.permutation(len(test_u8))[:args.n_test]]
    train_clean = torch.from_numpy(train_u8).float() / 255.0
    test_clean = torch.from_numpy(test_u8).float() / 255.0

    conds = build_conditions(args.amp_b, args.ratios, args.control_ratio)
    names = args.conditions or list(conds)
    os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)

    # a few images with the cues planted, for the illustration in the paper
    ex_path = os.path.join(args.out, "cue_examples.npz")
    if not os.path.exists(ex_path):
        c = test_clean[:6]
        zero, one = torch.zeros(6, dtype=torch.long), torch.ones(6, dtype=torch.long)
        ex = {"clean": c.numpy(), "ratios": np.array(args.ratios), "amp_b": args.amp_b}
        for r in args.ratios:
            amp_a = args.amp_b / r
            ex[f"label0_r{r:g}"] = apply_cues(c, zero, zero, amp_a, args.amp_b).numpy()
            ex[f"label1_r{r:g}"] = apply_cues(c, one, one, amp_a, args.amp_b).numpy()
            ex[f"conflict_r{r:g}"] = apply_cues(c, one, zero, amp_a, args.amp_b).numpy()
        np.savez_compressed(ex_path, **ex)
    for name in names:
        for seed in args.seeds:
            stem = os.path.join(args.out, "runs", f"{name}_s{seed}")
            if os.path.exists(stem + ".json"):
                continue
            res, per_image = run_one(name, conds[name], seed, train_clean, test_clean, args, device)
            np.savez_compressed(stem + ".npz", **per_image)
            with open(stem + ".json", "w") as f:
                json.dump(res, f, indent=1)
            print(f"{name:16s} seed {seed}  acc {res['acc_test']:.3f}  A-only {res['acc_A_only']:.3f}  "
                  f"B-only {res['acc_B_only']:.3f}  follow-B {res['conflict_follow_B']:.3f}  "
                  f"reliance_B {res['reliance_B']:.3f}  train {res['train_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
