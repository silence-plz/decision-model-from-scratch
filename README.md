# Decision Models from Scratch

A visual, module-by-module course on building decision models that turn a state and an explicit question schema into typed, probabilistic judgments.

The runnable Chun model lives in [chun/](chun/README.md). See [commands.md](commands.md) for setup, training, TensorBoard monitoring, smoke runs, and inference.

The course website is generated from the Markdown chapters in `docs/` and companion notebooks in `notebooks/`. It includes chapter navigation, searchable module cards, rendered notebook previews, KaTeX equations, and syntax-highlighted code.

## Build and preview the website

```sh
npm ci --prefix site
npm run build --prefix site
python3 -m http.server 8080 --directory site/dist
```

Open <http://localhost:8080/>. The original notebooks remain downloadable from their preview pages.

GitHub Pages deployment is configured in `.github/workflows/pages.yml`. In the repository settings, set **Pages → Build and deployment → Source** to **GitHub Actions**.

See [site/README.md](site/README.md) for details about the site build.
