# Sources and reproduction record

Revised 19 October 2026 for *A Neural Network by Hand: Reading a 2×2 Image*.

## Content and scope

The tutorial uses four constructed binary images: a black top row, bottom row, left column, and right column. Pixel order is row-major, black is 1, and white is 0. Horizontal targets are 1; vertical targets are 0. These are four of the 16 possible binary grids, not a representative image dataset. No labels or generalization claims are supplied for the other patterns.

The fully connected network has four inputs, two ReLU hidden neurons, an identity output, and 13 trainable parameters. Its initial hidden weights compare the two row averages in opposite directions. These weights are selected by hand; the article does not claim a random initialization learned them. Squared error and a learning rate of one-quarter make the worked update exact rational arithmetic.

The worked top-horizontal score changes from `1/2` to `111/128`. Its loss changes from `1/8` to `289/32768`, and the four-image mean loss changes from `1/16` to `3945/131072`. The article distinguishes a hand-designed representational solution, a single gradient step, a thresholded class decision, and performance on unseen data.

## Exposition and sources

Ji-Ha Kim's [blog](https://jiha-kim.github.io/), [Introduction to Stochastic Calculus](https://jiha-kim.github.io/posts/introduction-to-stochastic-calculus/), and [When Equivalent Weights Train Differently](https://jiha-kim.github.io/posts/when-equivalent-weights-train-differently/) were inspected as references for motivation-first exposition, explicit derivations, purposeful figures, focused callouts, and optional appendices. The design retains the same underlying Chirpy theme, with local reading-focused typography and spacing. No distinctive prose, figures, personal avatar, or branding from the reference blog was copied.

Stanford CS231n's [backpropagation notes](https://cs231n.github.io/optimization-2/) and [neural-network introduction](https://cs231n.github.io/neural-networks-1/) are linked for the computational-graph and activation background. The tiny dataset, numbers, derivations, exercises, and diagrams are constructed for this article.

## Exact checks

`assets/code/neural_network.py` is the reader-facing standard-library implementation. `scripts/verify_math.py` separately constructs the network in SymPy, differentiates its piecewise expressions, and compares the resulting gradients with the implementation and exact expected values.

Executed checks cover:

- All 13 worked-example gradients and simultaneous parameter updates.
- The four updated image scores, individual losses, and mean losses.
- A hand-selected exact representation of all four supplied targets.
- Full-batch mean-gradient updates from one unchanged parameter snapshot, including repeated-batch invariance.
- Centered finite differences at the smooth worked example.
- The chosen zero derivative at a ReLU corner and the difference between one-sided derivatives there.

ReLU's ordinary derivative at zero does not exist. The implementation deliberately chooses slope zero. The worked top-horizontal image has initial pre-activations 1 and −1, away from the corners; the vertical images encounter zero at initialization.

## Figure provenance

`scripts/create_figures.py` generates three figures in both light and dark themes, each as SVG and PNG:

- `image-dataset`: the four labeled images and the row-major pixel-position key; 1000 × 820.
- `image-network`: the fully connected 4 → 2 → 1 architecture and 13-parameter count; 1100 × 700.
- `image-features`: a row/column-contrast projection above the hidden representation; 900 × 1200, vertically stacked for narrower screens.

All image pixels and plotted coordinates are analytic, deterministic values. There are no measured samples, uncertainty estimates, smoothing, or random seeds. Both vertical examples overlap at the hidden-space origin and are explicitly labeled. Class names and marker shapes supplement color. Black/white pixel semantics do not invert with the site theme.

`figure-data.json` records the image vectors, targets, feature coordinates, parameters, gradients, predictions, losses, plotting semantics, dimensions, and dependency versions. Captions and alt text describe the figures. The source generator was executed after the final annotation adjustment. No comprehensive accessibility certification is claimed.

## Rendered-site checks

The revised site was built in production mode with Ruby 3.3.12, Jekyll 4.4.1, and Chirpy 7.6.0. The loopback preview was exercised in Chromium at desktop and mobile widths, including light/dark display, article contents links, the mobile contents dialog, search, and expandable worked answers. MathJax rendered the equations without reported math errors; the Mermaid dependency diagram rendered. The checked mobile page had no page-level horizontal overflow; wide equations retain their own horizontal scrolling.

These are local-preview observations, not evidence of a public deployment or a complete browser-compatibility audit. Some theme libraries and fonts use external CDNs.

## Theme and software

- [Chirpy](https://github.com/cotes2020/jekyll-theme-chirpy) 7.6.0 via the Ruby gem and the [Chirpy starter](https://github.com/cotes2020/chirpy-starter) structure; upstream license retained.
- [Chirpy post format](https://chirpy.cotes.page/posts/write-a-new-post/) for MathJax, Mermaid, prompt blocks, and image variants.
- [SymPy](https://docs.sympy.org/) for independent symbolic verification.
- [Matplotlib](https://matplotlib.org/stable/) for the generated figures.

Ruby dependencies are pinned in `Gemfile.lock`; Python reproduction dependencies are pinned in `scripts/requirements.txt`. The downloadable project contains source, generated figure assets, and reproduction instructions, not installed dependency environments or a public deployment configuration.
