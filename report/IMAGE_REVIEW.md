# Visual review of report illustrations

Review date: project workspace `~/Desktop/CNN`.

## Scope

Reviewed the nine required illustrations in `report/images/` and created the review-only contact sheet `report/images/review_contact_sheet.png`. Original illustration files were not modified.

## Special check: `neuron_execution.png`

`neuron_execution.png` was verified against the current `scientific/neuron.py` output.

- The screenshot contains the original neuron calculation.
- It also contains the `ReLU tests:` section.
- Three ReLU test lines are visible for `z=-2.0`, `z=0.0`, and `z=3.0`.
- Pixel-band comparison against a fresh terminal capture of `scientific/neuron.py` showed matching text bands for the neuron output and ReLU tests.
- No replacement was needed. `report/images/Screenshot.png` was retained unchanged.

## Image status

| File | Dimensions | DPI | Status | Notes |
|---|---:|---:|---|---|
| `artificial_neuron.png` | 2365 × 1201 | 200 | Verified | Clean Matplotlib diagram; labels and formulas readable. |
| `relu_function.png` | 1573 × 974 | 200 | Verified | Correct ReLU shape, axes, origin, and labels. |
| `neuron_execution.png` | 1920 × 1080 | none | Verified with caveat | Correct current terminal output including ReLU tests; raw screenshot style differs from Matplotlib figures. |
| `mnist_samples.png` | 1974 × 1623 | 200 | Verified | 20 genuine MNIST test images, 2 per digit, labeled correctly. |
| `mlp_architecture.png` | 2520 × 981 | 200 | Verified | Architecture matches saved `mnist_mlp.keras`. |
| `forward_propagation.png` | 2520 × 1041 | 200 | Verified | Uses real model activations for MNIST test image index 0. |
| `softmax_output.png` | 1546 × 951 | 200 | Verified | Shows all ten real softmax probabilities for the same example. |
| `loss_function.png` | 1531 × 951 | 200 | Verified | Conceptual `L = -log(p_true)` figure; clearly not experimental model output. |
| `backpropagation.png` | 3025 × 1355 | 200 | Verified | Conceptual forward/backward diagram; no invented numerical gradients. |

## Contact sheet

`report/images/review_contact_sheet.png` is a 3 × 3 review grid with all nine filenames. It is for review only and is not referenced by `main.tex`.

Dimensions: 2980 × 2241, RGBA, 200 DPI.

## Issues found

No blocking visual or scientific errors were found.

Minor consistency notes:

- `neuron_execution.png` is a terminal screenshot rather than a Matplotlib figure. It is scientifically correct, but visually different from the other eight images: dark terminal background, window chrome, no embedded DPI metadata, and lower effective resolution.
- `loss_function.png` and `backpropagation.png` are intentionally conceptual. They are labeled as such and should not be presented as measured experimental results.
- `mnist_samples.png` preserves the original MNIST polarity: bright digit strokes on dark image cells. This is authentic to the dataset, but if the report prefers black digits on white cells, that would be a deliberate stylistic inversion rather than a correctness fix.

## Files requiring correction

None.
