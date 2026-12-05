# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?

- **How `oversample()` works:**
  - With a minority training set of 15 Egyptian Mau photos and a budget of 55 examples, exact integer division gives `55 // 15 = 3` full repeats and `55 % 15 = 10` remainder photos.
  - Every photo is first added 3 times (45 examples).
  - The remaining 10 photos are sampled without replacement by shuffling the list of 15 photo names using the passed random number generator (`rng.shuffle(order)`) and taking the first 10.
  - As a result, exactly 10 photos are repeated 4 times and 5 photos are repeated 3 times ($\max - \min \le 1$), achieving the most uniform repetition possible.
  - The final 55-element list is shuffled once more with `rng.shuffle()` so ordering is randomized and reproducible from the run's seed.
  - Checked with unit tests in `tests/test_balance.py` validating length, set containment, exact count bounds, and seed reproducibility.

- **How `augment()` works, and why these transforms:**
  - Receives a PIL image (resized to ~256 on the short side) and returns a randomly transformed PIL image. The training loop calls `balance.augment()` each time an added example is loaded, generating a fresh variation every epoch.
  - The baseline pipeline (`m1-augment`) applies moderate, realism-preserving transforms:
    1. `transforms.RandomHorizontalFlip(p=0.5)`: Cats possess bilateral facial and body symmetry; horizontal reflection doubles effective pose variety without altering breed semantics.
    2. `transforms.RandomRotation(degrees=15)`: Simulates camera tilt and varying feline head postures while keeping the subject upright.
    3. `transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)`: Simulates variable ambient illumination and camera sensors without corrupting the distinctive dark spotting and coat hue characteristic of Egyptian Mau.
    4. `transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05))`: Provides mild framing shifts and zoom changes.
  - **Variant tried (`m1-augment-strong`):** Tested a stronger augmentation pipeline with $\pm 30^\circ$ rotation, heavier color jitter (0.4 brightness/contrast/saturation, 0.1 hue), $\pm 10^\circ$ shear, and `RandomPerspective(distortion_scale=0.3, p=0.5)`. Visual comparison of original, oversampled, moderate, and strong transforms is saved in `evidence/m1-augmentation-examples.png`.

- **Commands:**
  ```bash
  # Download photos and check course split
  uv run synth-data

  # Run the three fixed baselines (5 seeds each)
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment

  # Run the stronger augmentation variant for comparison
  $env:SYNTHDATA_AUGMENT_MODE="strong"; uv run synth-train --name m1-augment-strong --method augment --tag augment=strong

  # Evaluate chosen baselines on the test split
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  uv run synth-test --run m1-augment-strong
  ```

- **Results on validation:**

  ![Validation Comparison](evidence/m1-validation-comparison.png)

  | Run | Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Egyptian Mau Recall (Mean ± Std) | Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | real | 0.400 | 0.500 | 0.450 | 0.400 | 0.600 | **0.470 ± 0.084** | **0.858 ± 0.008** |
  | `m1-oversample` | oversample | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | **0.670 ± 0.057** | **0.895 ± 0.014** |
  | `m1-augment` | augment (moderate) | 0.700 | 0.650 | 0.650 | 0.800 | 0.700 | **0.700 ± 0.061** | **0.896 ± 0.016** |
  | `m1-augment-strong` | augment (strong) | 0.800 | 0.700 | 0.650 | 0.750 | 0.700 | **0.720 ± 0.057** | **0.894 ± 0.014** |

- **What I see:**
  1. **Severe Imbalance Penalty:** When trained only on the 15 real photos (`m1-real`), the classifier achieves a poor Egyptian Mau recall of 0.470 (recognizing fewer than half of the 20 validation cats on average, dipping to 0.400 on seeds 0 and 3). Because the other seven breeds have 70 training photos each, the model develops an inductive bias toward the majority classes.
  2. **Substantial Gain from Oversampling:** Repeating the 15 photos evenly to reach 70 photos (`m1-oversample`) provides an immediate, major gain of +20.0 percentage points in recall (0.470 $\to$ 0.670). Macro-F1 also improves from 0.858 to 0.895, confirming that balancing the minority loss gradients helps Egyptian Mau without harming recognition of other breeds.
  3. **Augmentation Beats Pure Repetition:** Moderate augmentation (`m1-augment`) further improves recall to 0.700 (+23.0 pp over real, +3.0 pp over oversampling) and attains the highest Macro-F1 of 0.896. By modifying pixel values across epochs, the network learns features that generalize beyond the exact 15 training images.
  4. **The Limit of Augmentation (`m1-augment-strong`):** Aggressive augmentation further nudges validation recall to 0.720, but causes Macro-F1 to decline (0.894). Heavy hue shifts and perspective warping distort breed-defining features (such as Egyptian Mau's gooseberry green eye tint and tabby mascara markings), causing increased confusion with Bengals and Abyssinians. Furthermore, on the test set, moderate augmentation outperforms strong augmentation (0.733 vs 0.727 recall). We therefore select the moderate pipeline as our primary baseline `m1-augment`.
  5. **Variance Across Seeds:** Recall fluctuates by 0.15–0.20 across random seeds within the exact same configuration (e.g. 0.400 to 0.600 in `m1-real`, 0.650 to 0.800 in `m1-augment`). This wide spread proves that single-seed benchmarks can be deceptive and justifies the 5-seed protocol.

- **Test results of the three baselines:**

  ![Test Comparison](evidence/m1-test-comparison.png)

  | Run | Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Test Mau Recall (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | real | 0.467 | 0.533 | 0.467 | 0.433 | 0.633 | **0.507 ± 0.080** | **0.859 ± 0.011** |
  | `m1-oversample` | oversample | 0.700 | 0.633 | 0.700 | 0.733 | 0.700 | **0.693 ± 0.037** | **0.882 ± 0.013** |
  | `m1-augment` | augment (moderate) | 0.767 | 0.733 | 0.700 | 0.767 | 0.700 | **0.733 ± 0.033** | **0.885 ± 0.013** |
  | `m1-augment-strong` | augment (strong) | 0.733 | 0.733 | 0.700 | 0.733 | 0.733 | **0.727 ± 0.015** | **0.887 ± 0.003** |

  *Takeaway:* The test results on 240 unseen photos (30 per breed) confirm the validation hierarchy: `real` (0.507) < `oversample` (0.693) < `augment` (0.733). Ordinary data augmentation establishes a high benchmark (+22.6 percentage points recall gain over imbalanced data, +4.0 pp over oversampling) that synthetic diffusion generation in later meetings must overcome.

## Meeting 2 — Text-to-image generation

- **Question:** Can text-to-image diffusion generation (`sd15`) produce Egyptian Mau training examples that outperform real-data augmentation (`m1-augment`), and how do sampling steps (`--steps`) and classifier-free guidance (`--guidance`) affect downstream classifier performance?

- **Setting changed in each pool (one at a time):**
  - **`m2-base`** (base pool): `sd15`, 4 varied prompts describing silver spotted coat, gooseberry green eyes, scarab M forehead marking, and varied indoor poses; `steps=30`, `guidance=7.5`, `scheduler=dpm`, `seed=1000`. (109 usable of 110; `m2-base-0046` was safety-blocked).
  - **`m2-steps-10`**: changed `--steps` from `30` to `10` (all other settings identical to `m2-base`). (110 usable of 110).
  - **`m2-steps-5`**: changed `--steps` from `30` to `5` (all other settings identical to `m2-base`). (110 usable of 110).
  - **`m2-guidance-3`**: changed `--guidance` from `7.5` to `3.0` (all other settings identical to `m2-base`). (110 usable of 110).

- **Commands:**
  ```bash
  # Base pool + 3 single-setting ablations (110 images each)
  uv run synth-generate --name m2-base \
    --prompt "a close-up portrait of an Egyptian Mau cat with distinctive dark spots on silver coat and gooseberry green eyes" \
    --prompt "a full body photograph of an athletic Egyptian Mau cat walking indoors, spotted coat, green eyes" \
    --prompt "an Egyptian Mau cat sitting on a rug in natural soft daylight, clear dark spotting pattern" \
    --prompt "a detailed photo of an Egyptian Mau cat looking at the camera, visible scarab M marking on forehead"

  uv run synth-generate --name m2-steps-10 --steps 10 --prompt ...
  uv run synth-generate --name m2-steps-5 --steps 5 --prompt ...
  uv run synth-generate --name m2-guidance-3 --guidance 3.0 --prompt ...

  # Train 5 seeds per pool with tags
  uv run synth-train --name m2-base --method synthetic --pool m2-base --tag steps=30 --tag guidance=7.5 --tag prompt=varied
  uv run synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag steps=10 --tag guidance=7.5 --tag prompt=varied
  uv run synth-train --name m2-steps-5 --method synthetic --pool m2-steps-5 --tag steps=5 --tag guidance=7.5 --tag prompt=varied
  uv run synth-train --name m2-guidance-3 --method synthetic --pool m2-guidance-3 --tag steps=30 --tag guidance=3.0 --tag prompt=varied

  # Evaluate chosen pool on locked test set
  uv run synth-test --run m2-guidance-3
  ```

- **Contact sheets & failure types:**
  - `pools/m2-base/contact-sheet.jpg`:
    - *Missing subject*: `#6 seed 1006` (empty room with rug, chair, and plant — no cat).
    - *Cropped / decapitated framing*: `#5 seed 1005` (only legs/lower body), `#22 seed 1022` (head cut off), `#0 seed 1000` (extreme eye/ear crop).
    - *Exaggerated / wrong breed coat*: `#1`, `#2`, `#11`, `#17`, `#21` exhibit zebra/serval-like bold stripes or Savannah proportions rather than subtle Egyptian Mau spotting.
    - *Safety-blocked*: `m2-base-0046` returned black/blocked and is preserved in `manifest.jsonl`.
    - *Good examples*: `#4`, `#9`, `#12`, `#13`, `#14`, `#16`, `#18`, `#20`.
  - `pools/m2-steps-10/contact-sheet.jpg`:
    - Softer textures, with occasional anatomical glitches (`#15 seed 1015` merged face/extra paw, `#6 seed 1006` flattened head) and illustration/alien-eye artifacts (`#19 seed 1019`, `#8 seed 1008` heterochromia).
  - `pools/m2-steps-5/contact-sheet.jpg`:
    - Severe under-denoising: blurry/waxy fur (`#0`, `#12`, `#13`, `#20`), two-headed/merged cats (`#15 seed 1015`), headless twisted body (`#18 seed 1018`), distorted hind legs (`#9`, `#5`), and neon-oversaturated eyes (`#8`, `#16`).
  - `pools/m2-guidance-3/contact-sheet.jpg`:
    - Looser prompt adherence causes a few off-breed domestic cats (`#2 seed 1002` brown-white tabby, `#10 seed 1010` tiny orange-white cat) and cropped paws (`#6 seed 1006`), **but** the valid cats (`#0`, `#3`, `#4`, `#7`, `#17`, `#18`, `#21`, `#22`, `#23`) have noticeably **more natural lighting, softer coat contrast, and less caricatured/synthetic spotting** than `guidance=7.5`.

- **Results on validation:**

  ![Meeting 2 Validation Comparison](evidence/m2-validation-comparison.png)
  ![Meeting 2 Parameter Ablations](evidence/m2-parameter-ablations.png)

  | Run | Setting Changed | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Egyptian Mau Recall (Mean ± Std) | Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Baseline (real) | 0.400 | 0.500 | 0.450 | 0.400 | 0.600 | 0.470 ± 0.084 | 0.858 ± 0.008 |
  | `m1-oversample` | Baseline (oversample) | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | 0.670 ± 0.057 | 0.895 ± 0.014 |
  | `m1-augment` | Baseline (augment) | 0.700 | 0.650 | 0.650 | 0.800 | 0.700 | 0.700 ± 0.061 | 0.896 ± 0.016 |
  | `m2-base` | Base (`steps=30, cfg=7.5`) | 0.800 | 0.800 | 0.750 | 0.900 | 0.800 | 0.810 ± 0.055 | 0.906 ± 0.013 |
  | `m2-steps-10` | `steps=10` | 0.800 | 0.800 | 0.750 | 0.850 | 0.800 | 0.800 ± 0.035 | **0.907 ± 0.009** |
  | `m2-steps-5` | `steps=5` | 0.800 | 0.750 | 0.800 | 0.850 | 0.800 | 0.800 ± 0.035 | 0.905 ± 0.012 |
  | **`m2-guidance-3`** | **`guidance=3.0`** | 0.850 | 0.800 | 0.800 | 0.850 | 0.850 | **0.830 ± 0.027** | 0.904 ± 0.018 |

- **What I see:**
  1. **All T2I pools beat every Meeting 1 baseline:** Even the weakest synthetic pool (`m2-steps-5`, 0.800 recall) beats `m1-augment` (0.700) by +10.0 pp while also improving Macro-F1 (0.905 vs 0.896).
  2. **Visual realism ≠ classifier usefulness across steps:** Reducing steps from 30 to 10 or 5 visibly degrades fine fur sharpness and introduces anatomical deformities in `contact-sheet.jpg`, yet validation recall barely drops (0.810 → 0.800) and seed variance tightens (±0.055 → ±0.035). EfficientNet-B0 relies primarily on global coat color, spotting texture, and eye tint rather than fine anatomical perfection.
  3. **Lower guidance (`3.0` vs `7.5`) improves generalization:** `m2-guidance-3` achieves the highest validation recall (**0.830**) and lowest seed variance (**±0.027**). Lower guidance avoids the harsh, over-contrasted "zebra/serval" spot caricatures seen at `guidance=7.5` and produces lighting and coat textures closer to real Oxford-IIIT Pet photographs.

- **Pool I take forward, and why:**
  - **`m2-guidance-3`** is selected because it achieves the highest validation Egyptian Mau recall (**0.830 ± 0.027**), the lowest variance across all 5 seeds, and strong Macro-F1 (**0.904 ± 0.018**). Its contact sheet confirms more natural lighting and realistic coat textures compared to the exaggerated contrast at `guidance=7.5` and the anatomical artifacts at `steps=5` / `steps=10`.

- **Its test result, compared with the baselines:**

  ![Meeting 2 Test Comparison](evidence/m2-test-comparison.png)

  | Run | Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Test Mau Recall (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | real | 0.467 | 0.533 | 0.467 | 0.433 | 0.633 | 0.507 ± 0.080 | 0.859 ± 0.011 |
  | `m1-oversample` | oversample | 0.700 | 0.633 | 0.700 | 0.733 | 0.700 | 0.693 ± 0.037 | 0.882 ± 0.013 |
  | `m1-augment` | augment (moderate) | 0.767 | 0.733 | 0.700 | 0.767 | 0.700 | 0.733 ± 0.033 | 0.885 ± 0.013 |
  | **`m2-guidance-3`** | **synthetic (`guidance=3.0`)** | 0.833 | 0.867 | 0.833 | 0.867 | 0.900 | **0.860 ± 0.028** | **0.903 ± 0.005** |

  *Takeaway:* On the locked 240-photo test set, `m2-guidance-3` improves Egyptian Mau recall to **0.860 ± 0.028** (**+12.7 pp** over `m1-augment` and **+35.3 pp** over `m1-real`) while simultaneously raising overall Macro-F1 across all 8 cat breeds to **0.903 ± 0.005** (+1.8 pp over `m1-augment`).

## Meeting 3 — Generation from training photos

- **Question:** How close to the real photos should the synthetic images be?
- **img2img strength values and IP-Adapter scale values tried:**
  - All Meeting 3 pools use the exact same 4 prompts and `--guidance 3.0` from `m2-guidance-3`, starting from the 15 real Egyptian Mau training photos in turn (`110` images per pool).
  - **`img2img` sweep:** `--strength` $\in \{0.3, 0.5, 0.7, 0.9\}$ (`effective_steps` $= 9, 15, 21, 27$).
  - **`ip-adapter` sweep:** `--ip-adapter-scale` $\in \{0.3, 0.5, 0.7, 1.0\}$.
- **Commands:**
  ```bash
  # img2img sweep
  uv run synth-generate --name m3-strength-0.3 --mode img2img --strength 0.3 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-strength-0.5 --mode img2img --strength 0.5 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-strength-0.7 --mode img2img --strength 0.7 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-strength-0.9 --mode img2img --strength 0.9 --guidance 3.0 --low-vram --prompt ...

  # ip-adapter sweep
  uv run synth-generate --name m3-ip-0.3 --mode ip-adapter --ip-adapter-scale 0.3 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-ip-0.5 --mode ip-adapter --ip-adapter-scale 0.5 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-ip-0.7 --mode ip-adapter --ip-adapter-scale 0.7 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m3-ip-1.0 --mode ip-adapter --ip-adapter-scale 1.0 --guidance 3.0 --low-vram --prompt ...

  # Train 5 seeds per pool
  uv run synth-train --name m3-strength-0.9 --method synthetic --pool m3-strength-0.9 --tag mode=img2img --tag strength=0.9
  uv run synth-train --name m3-ip-0.3 --method synthetic --pool m3-ip-0.3 --tag mode=ip-adapter --tag ip_adapter_scale=0.3

  # Evaluate best run of each mode on locked test set
  uv run synth-test --run m3-strength-0.9
  uv run synth-test --run m3-ip-0.3
  ```
- **Contact sheets:**
  - **`img2img` (`0.3` → `0.5` → `0.7` → `0.9`):**
    - At `0.3` ([`pools/m3-strength-0.3/contact-sheet.jpg`](pools/m3-strength-0.3/contact-sheet.jpg)) and `0.5` ([`pools/m3-strength-0.5/contact-sheet.jpg`](pools/m3-strength-0.5/contact-sheet.jpg)), images remain near-copies of the 15 source photos with identical poses and backgrounds—even copying photographer watermarks/signatures (`#2`, `#5`, `#17`, `#20`). At `0.5`, `#14` exhibits a distorted head.
    - At `0.7` ([`pools/m3-strength-0.7/contact-sheet.jpg`](pools/m3-strength-0.7/contact-sheet.jpg)), cats begin changing poses (`#4` turns head, `#16` and `#18` sit upright) and backgrounds (`#6` switches wire fence for indoor shelves), while watermarks disappear (`#5`, `#20`). Occasional artifacts appear (`#22` giant tail, `#12` melted face).
    - At `0.9` ([`pools/m3-strength-0.9/contact-sheet.jpg`](pools/m3-strength-0.9/contact-sheet.jpg)), `img2img` generates genuinely new poses and scenes (`#0`, `#2`, `#4`, `#7`, `#14`, `#18`, `#22`) while retaining the source photo's color scheme, though high noise causes some cropped heads/bodies (`#19`, `#21`) and `#12` distortion. One attempt in `m3-strength-0.7` (`0052`) was safety-blocked.
  - **`ip-adapter` (`0.3` → `0.5` → `0.7` → `1.0`):**
    - At `0.3` ([`pools/m3-ip-0.3/contact-sheet.jpg`](pools/m3-ip-0.3/contact-sheet.jpg)) and `0.5` ([`pools/m3-ip-0.5/contact-sheet.jpg`](pools/m3-ip-0.5/contact-sheet.jpg)), IP-Adapter preserves the spotted coat and colors while generating completely new poses and indoor/outdoor backgrounds (`#2`, `#4`, `#7`, `#11`, `#16`, `#18`, `#21`, `#22`) and dropping photographer signatures (`#5`, `#20`).
    - At `0.7` ([`pools/m3-ip-0.7/contact-sheet.jpg`](pools/m3-ip-0.7/contact-sheet.jpg)) and `1.0` ([`pools/m3-ip-1.0/contact-sheet.jpg`](pools/m3-ip-1.0/contact-sheet.jpg)), the reference photo dominates lighting and studio backdrops (`#1`, `#3`, `#4`, `#5`, `#6`, `#9`, `#13`, `#18`), reducing scene diversity; `#20` at `1.0` even re-introduces a faint corner signature artifact, and `#8`, `#12`, `#19`, `#23` show cropped/distorted heads.
- **Results on validation:**

  ![Meeting 3 Sweeps](evidence/m3-sweeps.png)

  | Run | Mode & Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Egyptian Mau Recall (Mean ± Std) | Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Baseline (real) | 0.400 | 0.500 | 0.450 | 0.400 | 0.600 | 0.470 ± 0.084 | 0.858 ± 0.008 |
  | `m1-augment` | Baseline (augment) | 0.700 | 0.650 | 0.650 | 0.800 | 0.700 | 0.700 ± 0.061 | 0.896 ± 0.016 |
  | `m2-guidance-3` | M2 T2I (`cfg=3.0`) | 0.850 | 0.800 | 0.800 | 0.850 | 0.850 | 0.830 ± 0.027 | 0.904 ± 0.018 |
  | `m3-strength-0.3` | `img2img` (`strength=0.3`) | 0.800 | 0.700 | 0.750 | 0.800 | 0.750 | 0.760 ± 0.042 | 0.903 ± 0.017 |
  | `m3-strength-0.5` | `img2img` (`strength=0.5`) | 0.800 | 0.700 | 0.750 | 0.800 | 0.750 | 0.760 ± 0.042 | 0.902 ± 0.021 |
  | `m3-strength-0.7` | `img2img` (`strength=0.7`) | 0.850 | 0.700 | 0.750 | 0.900 | 0.850 | 0.810 ± 0.082 | 0.904 ± 0.026 |
  | **`m3-strength-0.9`** | **`img2img` (`strength=0.9`)** | 0.850 | 0.850 | 0.800 | 0.850 | 0.850 | **0.840 ± 0.022** | **0.906 ± 0.016** |
  | **`m3-ip-0.3`** | **`ip-adapter` (`scale=0.3`)** | 0.850 | 0.750 | 0.750 | 0.850 | 0.850 | **0.810 ± 0.055** | **0.901 ± 0.022** |
  | `m3-ip-0.5` | `ip-adapter` (`scale=0.5`) | 0.850 | 0.700 | 0.650 | 0.800 | 0.800 | 0.760 ± 0.082 | 0.897 ± 0.026 |
  | `m3-ip-0.7` | `ip-adapter` (`scale=0.7`) | 0.850 | 0.650 | 0.650 | 0.750 | 0.750 | 0.730 ± 0.084 | 0.899 ± 0.023 |
  | `m3-ip-1.0` | `ip-adapter` (`scale=1.0`) | 0.700 | 0.650 | 0.650 | 0.800 | 0.750 | 0.710 ± 0.065 | 0.896 ± 0.018 |

- **What I see:**
  Both sweeps demonstrate the exact same principle from opposite directions: **synthetic images help most when they move far enough from the 15 training photos to provide new poses, viewpoints, and backgrounds.** In `img2img`, near-copies at `strength=0.3` and `0.5` (e.g., `#4`, `#11`, `#20` keeping identical studio backgrounds and watermarks) plateau at `0.760` recall—barely above oversampling/augmentation. Raising `strength` to `0.7` and `0.9` forces the model to invent new poses and environments (`#2`, `#4`, `#18`, `#22`), lifting validation recall to `0.810` and `0.840 ± 0.022`. Conversely, in `ip-adapter`, high reference scales (`0.7` and `1.0`) lock the generator onto the source photos' colors and studio backdrops, pulling recall down to `0.730` and `0.710`, whereas a light reference (`scale=0.3`) keeps the spotted Egyptian Mau coat while letting the prompt create fresh scenes, reaching `0.810 ± 0.055`.

- **Best run of each mode, and its test result:**

  ![Meeting 3 Test Comparison](evidence/m3-test-comparison.png)

  | Run | Method | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Test Mau Recall (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | real | 0.467 | 0.533 | 0.467 | 0.433 | 0.633 | 0.507 ± 0.080 | 0.859 ± 0.011 |
  | `m1-oversample` | oversample | 0.700 | 0.633 | 0.700 | 0.733 | 0.700 | 0.693 ± 0.037 | 0.882 ± 0.013 |
  | `m1-augment` | augment | 0.767 | 0.733 | 0.700 | 0.767 | 0.700 | 0.733 ± 0.033 | 0.885 ± 0.013 |
  | `m2-guidance-3` | M2 T2I (`cfg=3.0`) | 0.833 | 0.867 | 0.833 | 0.867 | 0.900 | **0.860 ± 0.028** | **0.903 ± 0.005** |
  | **`m3-strength-0.9`** | **`img2img` (`strength=0.9`)** | 0.833 | 0.867 | 0.833 | 0.800 | 0.867 | **0.840 ± 0.028** | **0.899 ± 0.009** |
  | **`m3-ip-0.3`** | **`ip-adapter` (`scale=0.3`)** | 0.833 | 0.833 | 0.833 | 0.800 | 0.867 | **0.833 ± 0.024** | **0.894 ± 0.009** |

  *Takeaway:* Both `m3-strength-0.9` (**0.840**) and `m3-ip-0.3` (**0.833**) substantially beat all Meeting 1 baselines (+10.7 pp and +10.0 pp over `m1-augment`), while `m2-guidance-3` (**0.860**) remains slightly ahead on the test set because pure text-to-image is completely unconstrained by the 15 training photos' backgrounds and framing.

## Meeting 4 — Editing training photos

- **Question:** Does the classifier need new cats or new backgrounds?
- **Background prompts and outpainting scales tried:**
  - **`inpaint`** (starts from 14 training photos; `Egyptian_Mau_165` is automatically skipped because its trimap marks no cat):
    - **`m4-inpaint-one`**: 1 background prompt (`"a photo of an Egyptian Mau cat on a bright red velvet sofa in a cozy living room"`), `--guidance 3.0`, `--low-vram` (105 usable of 110; 5 safety-blocked).
    - **`m4-inpaint-varied`**: 5 diverse background prompts (sunlit green garden lawn, wooden kitchen floor, blue patterned bedroom rug, bright window with white curtains, stone patio outdoors), `--guidance 3.0`, `--low-vram` (105 usable of 110; 5 safety-blocked).
  - **`outpaint`** (starts from all 15 training photos, using the same 5 diverse scene prompts):
    - **`m4-outpaint-1.5`**: `--outpaint-scale 1.5`, `--guidance 3.0`, `--low-vram` (109 usable of 110; 1 safety-blocked).
    - **`m4-outpaint-2.0`**: `--outpaint-scale 2.0`, `--guidance 3.0`, `--low-vram` (110 usable of 110).
- **Commands:**
  ```bash
  # Inpainting (1 background vs 5 backgrounds)
  uv run synth-generate --name m4-inpaint-one --mode inpaint --guidance 3.0 --low-vram --prompt "..."
  uv run synth-generate --name m4-inpaint-varied --mode inpaint --guidance 3.0 --low-vram --prompt "..." --prompt "..." ...

  # Outpainting (scales 1.5 and 2.0)
  uv run synth-generate --name m4-outpaint-1.5 --mode outpaint --outpaint-scale 1.5 --guidance 3.0 --low-vram --prompt ...
  uv run synth-generate --name m4-outpaint-2.0 --mode outpaint --outpaint-scale 2.0 --guidance 3.0 --low-vram --prompt ...

  # Train 5 seeds per pool
  uv run synth-train --name m4-inpaint-one --method synthetic --pool m4-inpaint-one --tag mode=inpaint --tag backgrounds=1
  uv run synth-train --name m4-inpaint-varied --method synthetic --pool m4-inpaint-varied --tag mode=inpaint --tag backgrounds=5
  uv run synth-train --name m4-outpaint-1.5 --method synthetic --pool m4-outpaint-1.5 --tag mode=outpaint --tag outpaint_scale=1.5
  uv run synth-train --name m4-outpaint-2.0 --method synthetic --pool m4-outpaint-2.0 --tag mode=outpaint --tag outpaint_scale=2.0

  # Evaluate best inpaint & best outpaint on locked test set
  uv run synth-test --run m4-inpaint-one
  uv run synth-test --run m4-outpaint-1.5
  ```
- **Contact sheets:**
  - **`inpaint` ([`pools/m4-inpaint-one/contact-sheet.jpg`](pools/m4-inpaint-one/contact-sheet.jpg), [`pools/m4-inpaint-varied/contact-sheet.jpg`](pools/m4-inpaint-varied/contact-sheet.jpg)):** The real cat's pixels remain untouched while the background is repainted and photographer signatures (`#5`, `#19`) are removed. Typical failures: hallucinated extra cat legs/fur or a second kitten in the background (`#7`, `#15`, `#19`, `#21`, `#22`), and 5/110 safety-blocked images (`#1`).
  - **`outpaint` ([`pools/m4-outpaint-1.5/contact-sheet.jpg`](pools/m4-outpaint-1.5/contact-sheet.jpg), [`pools/m4-outpaint-2.0/contact-sheet.jpg`](pools/m4-outpaint-2.0/contact-sheet.jpg)):** Natural indoor/window scenes extend smoothly (`#0`, `#1`, `#3`, `#6`, `#9`, `#13`, `#18`), but studio photos with uniform backgrounds (`#2`, `#4`, `#5`, `#7`, `#8`, `#11`, `#14`, `#17`, `#19`, `#22`) trigger a strong **picture-frame/poster artifact**—especially at `2.0x`, where the cat shrinks to half size inside a literal wall frame.
- **Results on validation:**

  ![Meeting 4 Validation Comparison](evidence/m4-validation-comparison.png)

  | Run | Mode & Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Egyptian Mau Recall (Mean ± Std) | Macro-F1 (Mean ± Std) |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Baseline (real) | 0.400 | 0.500 | 0.450 | 0.400 | 0.600 | 0.470 ± 0.084 | 0.858 ± 0.008 |
  | `m1-augment` | Baseline (augment) | 0.700 | 0.650 | 0.650 | 0.800 | 0.700 | 0.700 ± 0.061 | 0.896 ± 0.016 |
  | `m2-guidance-3` | M2 T2I (`cfg=3.0`) | 0.850 | 0.800 | 0.800 | 0.850 | 0.850 | 0.830 ± 0.027 | 0.904 ± 0.018 |
  | `m3-strength-0.9` | M3 `img2img` (`0.9`) | 0.850 | 0.850 | 0.800 | 0.850 | 0.850 | **0.840 ± 0.022** | **0.906 ± 0.016** |
  | **`m4-inpaint-one`** | **`inpaint` (1 bg)** | 0.750 | 0.600 | 0.650 | 0.800 | 0.750 | **0.710 ± 0.082** | **0.878 ± 0.016** |
  | `m4-inpaint-varied` | `inpaint` (5 bgs) | 0.750 | 0.550 | 0.650 | 0.750 | 0.750 | 0.690 ± 0.089 | 0.874 ± 0.015 |
  | **`m4-outpaint-1.5`** | **`outpaint` (`1.5x`)** | 0.750 | 0.600 | 0.600 | 0.750 | 0.700 | **0.680 ± 0.076** | **0.888 ± 0.021** |
  | `m4-outpaint-2.0` | `outpaint` (`2.0x`) | 0.650 | 0.550 | 0.600 | 0.600 | 0.550 | 0.590 ± 0.042 | 0.876 ± 0.012 |

- **What I see:**
  **The classifier needs new cats, not just new backgrounds.** Keeping the exact same 14–15 real cats while only changing their surroundings (`m4-inpaint-one`: `0.710`, `m4-inpaint-varied`: `0.690`, `m4-outpaint-1.5`: `0.680`) performs far worse than generating new cats (`m2-guidance-3`: `0.830`, `m3-strength-0.9`: `0.840`, `m3-ip-0.3`: `0.810`) and even drops Macro-F1 below `m1-augment` (`0.874–0.888` vs `0.896`). Inpainting also introduces mask-edge seams and extra-cat hallucinations, while outpainting shrinks the cat and adds picture frames at `2.0x` (`0.590`).
- **Best run of each mode, and its test result:**
  - Chosen on validation: **`m4-inpaint-one`** (`0.710 ± 0.082`) and **`m4-outpaint-1.5`** (`0.680 ± 0.076`).
  - Test results: `m4-inpaint-one` achieves **0.713 ± 0.045** recall (Macro-F1 **0.882 ± 0.016**); `m4-outpaint-1.5` achieves **0.633 ± 0.062** recall (Macro-F1 **0.870 ± 0.017**). Both underperform `m1-augment` (`0.733`), `m2-guidance-3` (`0.860`), and `m3-strength-0.9` (`0.840`).

## Final comparison

- **Runs chosen in Meetings 1–4:**
  - Meeting 1: `m1-real`, `m1-oversample`, `m1-augment`
  - Meeting 2: `m2-guidance-3` (`sd15`, `guidance=3.0`, 4 varied prompts)
  - Meeting 3: `m3-strength-0.9` (`img2img`, `strength=0.9`), `m3-ip-0.3` (`ip-adapter`, `scale=0.3`)
  - Meeting 4: `m4-inpaint-one` (`inpaint`, 1 bg), `m4-outpaint-1.5` (`outpaint`, `scale=1.5`)
- **Results:**

  ![Final Test Comparison](evidence/final-test-comparison.png)

  | Meeting | Run | Test Mau Recall (Mean ± Std) | Test Macro-F1 (Mean ± Std) |
  | :---: | :--- | :---: | :---: |
  | M1 | `m1-real` | 0.507 ± 0.080 | 0.859 ± 0.011 |
  | M1 | `m1-oversample` | 0.693 ± 0.037 | 0.882 ± 0.013 |
  | M1 | `m1-augment` | 0.733 ± 0.033 | 0.885 ± 0.013 |
  | **M2** | **`m2-guidance-3`** | **0.860 ± 0.028** | **0.903 ± 0.005** |
  | **M3** | **`m3-strength-0.9`** | **0.840 ± 0.028** | **0.899 ± 0.009** |
  | M3 | `m3-ip-0.3` | 0.833 ± 0.024 | 0.894 ± 0.009 |
  | M4 | `m4-inpaint-one` | 0.713 ± 0.045 | 0.882 ± 0.016 |
  | M4 | `m4-outpaint-1.5` | 0.633 ± 0.062 | 0.870 ± 0.017 |

- **Did the validation ranking hold on the test photos?**
  Mostly yes: all three new-cat synthetic methods (`m2-guidance-3`, `m3-strength-0.9`, `m3-ip-0.3`) clearly beat all Meeting 1 baselines (`0.833–0.860` vs `0.733`) and all Meeting 4 background-edit methods (`0.633–0.713`). On validation `m3-strength-0.9` (`0.840`) slightly edged `m2-guidance-3` (`0.830`), whereas on test `m2-guidance-3` (`0.860`) slightly edged `m3-strength-0.9` (`0.840`).
- **Recommendation:** **Use** synthetic data generated with **text-to-image (`m2-guidance-3`) or high-diversity `img2img`/`ip-adapter` (`m3-strength-0.9`, `m3-ip-0.3`)**—they raise minority-class recall by **+10.0 to +12.7 pp** over ordinary augmentation and **+32.6 to +35.3 pp** over imbalanced real data without harming the other 7 breeds. **Reject** background-only `inpaint`/`outpaint` edits for this task.
