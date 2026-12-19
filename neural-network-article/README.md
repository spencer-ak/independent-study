# A Neural Network by Hand: Reading a 2×2 Image

A complete article project using the actual [Chirpy Jekyll theme](https://github.com/cotes2020/jekyll-theme-chirpy), pinned by `Gemfile.lock`. Four binary pixels become a horizontal-or-vertical line classification task. The intuition-first article derives a 4 → 2 → 1 network, all 13 gradients, and one exact learning step, with original figures, worked exercises, and optional matrix and Python appendices.

## Main files

- `_posts/2026-10-18-neural-network-by-hand.md`: the editable article.
- `assets/img/neural-network-by-hand/`: three original figures in light/dark SVG and PNG, plus exact figure data.
- `assets/code/neural_network.py`: runnable four-pixel network with exact fractions and a mean-gradient batch-update function. It needs only the Python standard library.
- `scripts/verify_math.py`: independent SymPy checks of all 13 gradients, updates, four-image losses, batch behavior, and ReLU corners.
- `scripts/create_figures.py`: reproducible figure generator.
- `METHODS.md`: provenance, sources, and reproduction details.

The worked top-horizontal score changes from `1/2` to `111/128`. Mean loss over the four supplied images changes from `1/16` to `3945/131072`. Initial hidden features are deliberately hand-selected; the article makes no claim about training from arbitrary initialization or recognizing the other 12 possible binary grids.

## Read it locally

Use Ruby 3.x and run these commands from the project directory. This project was built with Ruby 3.3.12 and Chirpy 7.6.0. Chirpy 7.6 does not support Ruby 4.

```sh
bundle install
bundle exec jekyll serve --host 127.0.0.1 --port 4173
```

Open <http://127.0.0.1:4173/posts/neural-network-by-hand/>. The server binds only to your own computer. Chirpy loads some browser libraries and fonts from its configured CDNs, so this source project is not a fully offline reader.

On this workspace's Mac, Ruby 3.3 is already installed separately from the default Ruby 4. To reuse the dependencies installed while preparing this article:

```sh
PATH=/opt/homebrew/opt/ruby@3.3/bin:$PATH \
BUNDLE_PATH=../.article-build/gems \
bundle exec jekyll serve --host 127.0.0.1 --port 4173
```

That last command is specific to this workspace. For another machine, use the ordinary `bundle install` instructions above.

## Add the article to an existing Chirpy site

Copy the post and these asset directories into your site's corresponding folders:

```text
_posts/2026-10-18-neural-network-by-hand.md
assets/img/neural-network-by-hand/
assets/code/neural_network.py
```

The post enables `math: true`, `mermaid: true`, and `toc: true`. It uses Chirpy's documented math delimiters, built-in image path handling, and the `relative_url` filter for the code download. The local additions in `assets/css/jekyll-theme-chirpy.scss` provide reading-focused typography, figure captions, answer disclosures, and bounded equation/table scrolling. Merge the desired rules into your existing stylesheet rather than replacing your configuration or theme files. The separate `assets/img/study-mark.svg` is the included site's original four-pixel mark, not an article dependency.

## Prepare the included site for publication

This project is local and has not been published. Before deploying, set `url` to your real HTTPS origin, set `baseurl` if serving under a repository path, and choose the site title and author name in `_config.yml`. The current author label is the generic “Study Notes.” No email address, social profile, analytics account, or comment provider has been configured.

The included locale file leaves the article's content-license statement blank. Choose the license you want before publication. The upstream `LICENSE` covers the copied Chirpy starter material; it is not a new licensing decision for your original article.

Build with `JEKYLL_ENV=production bundle exec jekyll build`. Follow the official [Chirpy deployment documentation](https://chirpy.cotes.page/posts/getting-started/) for your chosen host. No deployment workflow or remote repository has been created here.

## Reproduce the calculations and figures

The reader-facing implementation requires only Python 3:

```sh
python3 assets/code/neural_network.py
```

The verification and figure tools use the separately recorded Python dependencies:

```sh
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements.txt
.venv/bin/python scripts/verify_math.py
.venv/bin/python scripts/create_figures.py
```

The project includes source code for every generated figure. `figure-data.json` records the analytic data and plotting semantics. No images or prose were copied from the reference blog.
