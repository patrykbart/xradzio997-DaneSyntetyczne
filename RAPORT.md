# Technical Report: Synthetic Data Generation with Diffusion Models for Imbalanced Cat Breed Classification

**Course:** Synthetic Data Generation with Diffusion Models  
**Task:** Improving *Egyptian Mau* (minority class, 15 training photos) recognition among 8 visually similar cat breeds from Oxford-IIIT Pet without harming the other 7 breeds (70 training photos each).  
**Fixed Protocol:** `EfficientNet-B0` (ImageNet pretrained, 8 epochs, batch size 64, 5 seeds: `0–4`), fixed added-data budget $B = 55$ per seed, locked test set ($240$ photos, $30$/breed), validation set ($160$ photos, $20$/breed).

---

## 1. Executive Summary & Recommendation

**Recommendation: USE** text-to-image synthetic data (**`m2-guidance-3`**, SD 1.5 with `--guidance 3.0` and 4 varied breed-specific prompts) or high-diversity `img2img` (`m3-strength-0.9`) / `ip-adapter` (`m3-ip-0.3`).

On the locked 240-photo test set across 5 paired seeds:
* **`m2-guidance-3`** raises *Egyptian Mau* recall from **0.507** (`m1-real`) and **0.733** (`m1-augment`) to **0.860 ± 0.028**, achieving a **strictly positive gain on every single seed**: **+0.127** over `m1-augment` (range `+0.067` to `+0.200`) and **+0.167** over `m1-oversample` (range `+0.133` to `+0.233`).
* **No harm to other breeds:** Overall Macro-F1 across all 8 breeds increases from **0.885** (`m1-augment`) to **0.903 ± 0.005**.
* **Cost:** Generating the 110-image `m2-guidance-3` pool on a 6 GB GTX 1660 Ti (`bfloat16`) took **62.0 min** (~33.8 s/image) with **0% safety-blocked** images (`110/110` usable).
* **Reject** background-only edits (`inpaint` / `outpaint`) for this task: they underperform ordinary augmentation (`0.713` and `0.633` test recall) because the classifier needs new cat poses and individuals, not just new backgrounds.

---

## 2. Final Comparison Across Meetings 1–4 (Locked Test Set)

![Final Test Comparison](evidence/final-test-comparison.png)
![Seed-by-Seed Deltas](evidence/final-deltas.png)

| Meeting | Run | Method / Setting | Test Mau Recall (Mean ± Std) | $\Delta$ vs Oversample [min, max] | $\Delta$ vs Augment [min, max] | Test Macro-F1 (Mean ± Std) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| M1 | `m1-real` | Imbalanced real (15 Mau) | 0.507 ± 0.080 | -0.187 [-0.300, -0.067] | -0.227 [-0.333, -0.067] | 0.859 ± 0.011 |
| M1 | `m1-oversample` | Uniform repetition (+55) | 0.693 ± 0.037 | 0.000 | -0.040 [-0.100, 0.000] | 0.882 ± 0.013 |
| M1 | `m1-augment` | Moderate augmentation (+55) | 0.733 ± 0.033 | +0.040 [0.000, +0.100] | 0.000 | 0.885 ± 0.013 |
| **M2** | **`m2-guidance-3`** | **T2I (`sd15`, `cfg=3.0`)** | **0.860 ± 0.028** | **+0.167 [+0.133, +0.233]** | **+0.127 [+0.067, +0.200]** | **0.903 ± 0.005** |
| **M3** | **`m3-strength-0.9`** | **`img2img` (`strength=0.9`)** | **0.840 ± 0.028** | **+0.147 [+0.067, +0.233]** | **+0.107 [+0.033, +0.167]** | **0.899 ± 0.009** |
| M3 | `m3-ip-0.3` | `ip-adapter` (`scale=0.3`) | 0.833 ± 0.024 | +0.140 [+0.067, +0.200] | +0.100 [+0.033, +0.167] | 0.894 ± 0.009 |
| M4 | `m4-inpaint-one` | `inpaint` (1 bg: red sofa) | 0.713 ± 0.045 | +0.020 [-0.033, +0.067] | -0.020 [-0.067, +0.033] | 0.882 ± 0.016 |
| M4 | `m4-outpaint-1.5` | `outpaint` (`scale=1.5`) | 0.633 ± 0.062 | -0.060 [-0.100, -0.033] | -0.100 [-0.200, -0.067] | 0.870 ± 0.017 |

**Did the validation ranking hold on the test photos?**  
Yes. All three new-cat synthetic methods (`m2-guidance-3`, `m3-strength-0.9`, `m3-ip-0.3`) clearly outperformed every Meeting 1 baseline and every Meeting 4 background-edit method on both validation (`0.810–0.840` vs `0.470–0.710`) and test (`0.833–0.860` vs `0.507–0.733`). On validation `m3-strength-0.9` (`0.840`) slightly edged `m2-guidance-3` (`0.830`), whereas on test `m2-guidance-3` (`0.860`) slightly edged `m3-strength-0.9` (`0.840`).

---

## 3. Answers to the Five Course Questions

1. **Does any synthetic method beat oversampling and augmentation on the test photos?**  
   Yes. `m2-guidance-3`, `m3-strength-0.9`, and `m3-ip-0.3` beat `m1-augment` on **every single one of the 5 seeds** (`+0.100` to `+0.127` mean recall, `+0.009` to `+0.018` Macro-F1).
2. **Which generation setting mattered most in Meeting 2, and why?**  
   **Classifier-free guidance (`--guidance`)** mattered most (`3.0` → `0.830` val recall vs `7.5` → `0.810`). At `guidance=7.5`, SD 1.5 exaggerated spots into high-contrast zebra/serval caricatures (`m2-base` `#2`, `#11`, `#17`, `#21`). Lowering guidance to `3.0` produced softer, natural lighting and coat textures closer to real Oxford-IIIT Pet photos. By contrast, reducing `--steps` from `30` to `10` or `5` degraded visual anatomy (`m2-steps-5` `#15`, `#18`) but barely changed validation recall (`0.810` → `0.800`).
3. **How close to the real photos should synthetic images be?**  
   **Far enough to invent new poses, viewpoints, and backgrounds.** Both Meeting 3 sweeps proved this from opposite directions: near-copies in `img2img` (`strength=0.3, 0.5`) plateaued at `0.760` val recall (and even copied photographer watermarks `#2`, `#5`, `#17`, `#20`), while `strength=0.9` reached `0.840`. In `ip-adapter`, high reference scales (`0.7, 1.0`) locked onto source studio backdrops (`0.730, 0.710`), whereas `scale=0.3` reached `0.810`.
4. **Does the classifier need new cats or new backgrounds?**  
   **New cats.** Keeping the exact same 14–15 real cats while replacing only their backgrounds (`m4-inpaint-one`: `0.710` val / `0.713` test; `m4-inpaint-varied`: `0.690` val) or framing (`m4-outpaint-1.5`: `0.680` val / `0.633` test) failed to beat `m1-augment` (`0.733` test). Inpainting suffered from mask seams and hallucinated extra-cat fur (`#7`, `#19`, `#21`, `#22`), while outpainting turned studio photos into framed wall pictures (`2.0x` `#2`, `#4`, `#14`).
5. **What does each method cost in generation time and failed images?**  
   Measured on NVIDIA GeForce GTX 1660 Ti (6 GB VRAM, `bfloat16`, 110 images/pool):
   * `m2-guidance-3` (T2I, 30 steps): **62.0 min** (33.8 s/img), **0% blocked** (`110/110` usable).
   * `m2-steps-10` / `m2-steps-5`: **25.3 min** / **16.8 min**, **0% blocked**.
   * `m3-strength-0.9` (`img2img`, 27 eff. steps, `--low-vram`): **50.8 min** (27.7 s/img), **0% blocked**.
   * `m3-ip-0.3` (`ip-adapter`, 30 steps, `--low-vram`): **63.1 min** (34.4 s/img), **0% blocked**.
   * `m4-inpaint-one` / `m4-inpaint-varied`: **~54.0 min** (29.4 s/img), **4.5% blocked** (`105/110` usable).
   * `m4-outpaint-1.5` / `m4-outpaint-2.0`: **54.1 min** (29.5 s/img), **0.9% / 0% blocked**.

---

## 4. 8-Minute Presentation Outline

* **0:00–1:00 — Question & Fixed Protocol:** Can diffusion-generated images improve *Egyptian Mau* (15 train photos) recall without hurting 7 other cat breeds? Fixed `EfficientNet-B0`, 5 seeds, budget $B=55$, locked 240-photo test set.
* **1:00–3:00 — Methods & Failure Modes:** Show `contact-sheet.jpg` examples from M2 (missing cat, serval stripes), M3 (copied watermarks at `strength=0.3` vs new poses at `0.9` / `ip-0.3`), and M4 (hallucinated kittens in `inpaint`, wall picture frames in `outpaint`).
* **3:00–6:00 — Validation & Test Results:** Walk through `m3-sweeps.png`, `final-test-comparison.png`, and `final-deltas.png` (showing all 5 seeds strictly positive for `m2-guidance-3`, `m3-strength-0.9`, `m3-ip-0.3`).
* **6:00–8:00 — Recommendation, Cost & Limitations:** Recommend `m2-guidance-3` (`0.860` test recall, `0.903` Macro-F1, 0% blocked, 62 min on GTX 1660 Ti); reject background-only edits; note 30 test photos/breed and 5 seeds as statistical sample-size limits.
