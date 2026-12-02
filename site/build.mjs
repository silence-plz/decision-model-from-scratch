import { cp, mkdir, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { dirname, posix } from 'node:path';
import MarkdownIt from 'markdown-it';
import texmath from 'markdown-it-texmath';
import katex from 'katex';
import highlight from 'highlight.js';

const root = new URL('../', import.meta.url);
const dist = new URL('./dist/', import.meta.url);
const read = (file) => readFile(new URL(file, root), 'utf8');
const escapeHtml = MarkdownIt().utils.escapeHtml;
const md = MarkdownIt({
  html: true,
  highlight(code, language) {
    return highlight.getLanguage(language)
      ? highlight.highlight(code, { language }).value
      : '';
  },
}).use(texmath, {
  engine: katex,
  delimiters: ['dollars', 'brackets'],
  katexOptions: { throwOnError: false },
});
md.renderer.rules.table_open = () => '<div class="table-scroll" tabindex="0"><table>\n';
md.renderer.rules.table_close = () => '</table></div>\n';

const chapters = (await readdir(new URL('docs/', root)))
  .filter((file) => /^\d+-.*\.md$/.test(file))
  .sort((a, b) => a.localeCompare(b, 'en', { numeric: true }))
  .map((file) => ({ file, slug: file.slice(0, -3), route: `chapters/${file.slice(0, -3)}/` }));
const notebooks = new Set((await readdir(new URL('notebooks/', root))).filter((file) => file.endsWith('.ipynb')));
const routes = new Map([
  ...chapters.map(({ file, route }) => [`docs/${file}`, route]),
  ...Array.from(notebooks, (file) => [`notebooks/${file}`, `labs/${file.slice(0, -6)}/`]),
]);
const repo = 'https://github.com/silence-plz/decision-model-from-scratch';
const brand = 'Decision Models';
const phases = [
  {
    number: '01', title: 'Mathematical foundations', range: 'Modules 01–07',
    description: 'Build the probability and decision theory needed to reason about confidence, calibration, utility, and abstention.',
  },
  {
    number: '02', title: 'Build the architecture', range: 'Modules 08–15',
    description: 'Turn a pretrained ModernBERT encoder into a variable-option decision model, one tensor shape at a time.',
  },
  {
    number: '03', title: 'Data and supervised training', range: 'Modules 16–21',
    description: 'Design decision data, distill teacher distributions, and establish a strong supervised baseline before RL.',
  },
  {
    number: '04', title: 'RL for calibrated decisions', range: 'Modules 22–29',
    description: 'Derive RLCD from first principles and test whether reinforcement learning improves calibrated decisions.',
  },
  {
    number: '05', title: 'Evaluation and research', range: 'Modules 30–34',
    description: 'Measure decision quality and systems cost, probe generalization, and reproduce the evidence behind the field.',
  },
  {
    number: '06', title: 'Multimodal decisions', range: 'Modules 35–36',
    description: 'Extend the system with vision and build the final e-commerce decision model.',
  },
];
const sourceText = (value) => Array.isArray(value) ? value.join('') : value ?? '';
const prefix = (route) => '../'.repeat(route.split('/').filter(Boolean).length);
const topicTitle = (title) => title.replace(/^Module\s+\d+\s*[—–:-]\s*/i, '');
function chapterSummary(source) {
  const paragraph = md.parse(source, {}).find((token) => token.type === 'inline'
    && token.content.length > 70
    && !/Decision Models from Scratch\s*·\s*Module\s+\d+/i.test(token.content)
    && !/We have completed the mathematical foundations/i.test(token.content));
  return (paragraph?.content ?? '')
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g, '$1')
    .replace(/[*_`~]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

async function write(file, content) {
  await mkdir(new URL(`${dirname(file)}/`, dist), { recursive: true });
  await writeFile(new URL(file, dist), content);
}

function renderMarkdown(source, file, route, ids = new Set()) {
  const env = {};
  const tokens = md.parse(source, env);
  const headings = [];
  const links = [];
  function visit(token) {
    const attr = token.type === 'image' ? 'src' : token.type === 'link_open' ? 'href' : null;
    const value = attr && token.attrGet(attr);
    if (value && !/^(?:[a-z][a-z\d+.-]*:|\/|#)/i.test(value)) {
      const [, path, suffix] = value.match(/^([^?#]+)(.*)$/s);
      const target = posix.normalize(posix.join(posix.dirname(file), decodeURI(path)));
      const destination = routes.get(target) ?? target;
      token.attrSet(attr, `${prefix(route)}${destination}${suffix}`);
      links.push({ target, file });
    }
    token.children?.forEach(visit);
  }
  tokens.forEach((token, index) => {
    visit(token);
    if (token.type !== 'heading_open') return;
    const titleToken = tokens[index + 1];
    const title = token.tag === 'h1' ? topicTitle(titleToken.content) : titleToken.content;
    if (token.tag === 'h1') {
      // Markdown chapters use "Module NN — Topic" as source headings. The
      // website shows the topic as the title and keeps the module number in
      // navigation and card metadata.
      titleToken.content = title;
      if (titleToken.children?.length === 1) titleToken.children[0].content = title;
    }
    const slug = title.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s+/g, '-') || 'section';
    let id = slug;
    for (let count = 1; ids.has(id); count++) id = `${slug}-${count}`;
    ids.add(id);
    token.attrSet('id', id);
    headings.push({ id, title, level: Number(token.tag.slice(1)) });
  });
  return { html: md.renderer.render(tokens, md.options, env), headings, links };
}

function layout(title, route, content) {
  const base = prefix(route);
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Build calibrated decision models from first principles with ModernBERT, PyTorch, supervised learning, and RLCD.">
  <title>${escapeHtml(title)}</title>
  <link rel="stylesheet" href="${base}static/katex/katex.min.css">
  <link rel="stylesheet" href="${base}static/highlight.css">
  <link rel="stylesheet" href="${base}static/style.css">
  <script defer src="${base}static/handbook.js"></script>
</head>
<body>
  <a class="skip" href="#main">Skip to content</a>
  <header class="top"><div class="top-inner">
    <a class="brand" href="${base}./">${brand}<span>from scratch</span></a>
    <nav aria-label="Main"><a href="${base}./#roadmap">Roadmap</a><a href="${base}./#modules">Chapters</a><a href="${base}./#notebooks">Notebooks</a><a href="${repo}">GitHub</a></nav>
  </div></header>
  <main id="main">${content}</main>
  <footer class="footer"><span>${brand} from Scratch · PyTorch + ModernBERT</span><a href="${repo}">Source repository</a></footer>
</body>
</html>`;
}

function moduleLink(chapter, base, current = '') {
  return `<a href="${base}${chapter.route}"${chapter.slug === current ? ' aria-current="page"' : ''}><span>${chapter.number}</span>${escapeHtml(chapter.title)}</a>`;
}

function renderOutput(output) {
  const data = output.data ?? {};
  if (data['image/png']) {
    const encoded = sourceText(data['image/png']).replace(/\s/g, '');
    if (/^[a-z\d+/]+=*$/i.test(encoded)) {
      return `<img class="output-image" alt="Saved notebook output" src="data:image/png;base64,${encoded}">`;
    }
  }
  const value = output.text ?? data['text/plain'] ?? output.traceback?.join('\n');
  return value ? `<pre class="output"><code>${escapeHtml(sourceText(value).replace(/\x1b\[[0-9;]*m/g, ''))}</code></pre>` : '';
}

await rm(dist, { recursive: true, force: true });
await mkdir(dist, { recursive: true });
await mkdir(new URL('static/fonts/', dist), { recursive: true });
await Promise.all([
  cp(new URL('docs/assets/', root), new URL('docs/assets/', dist), { recursive: true }),
  cp(new URL('notebooks/', root), new URL('notebooks/', dist), { recursive: true, filter: (source) => !source.split('/').pop().startsWith('.') }),
  cp(new URL('./static/', import.meta.url), new URL('static/', dist), { recursive: true }),
  cp(new URL('./node_modules/katex/dist/fonts/', import.meta.url), new URL('static/katex/fonts/', dist), { recursive: true }),
  ...['geist', 'geist-mono'].flatMap((family) => [
    cp(new URL(`./node_modules/@fontsource-variable/${family}/files/${family}-latin-wght-normal.woff2`, import.meta.url),
      new URL(`static/fonts/${family}.woff2`, dist)),
    cp(new URL(`./node_modules/@fontsource-variable/${family}/LICENSE`, import.meta.url),
      new URL(`static/fonts/${family}-LICENSE`, dist)),
  ]),
]);
await Promise.all([
  write('static/katex/katex.min.css', await read('site/node_modules/katex/dist/katex.min.css')),
  write('static/highlight.css', await read('site/node_modules/highlight.js/styles/github-dark-dimmed.css')),
  write('.nojekyll', ''),
]);

const localLinks = [];
for (const chapter of chapters) {
  const file = `docs/${chapter.file}`;
  const source = await read(file);
  const rendered = renderMarkdown(source, file, chapter.route);
  const heading = rendered.headings.find(({ level }) => level === 1);
  Object.assign(chapter, {
    ...rendered,
    number: chapter.slug.split('-')[0],
    title: topicTitle(heading?.title ?? chapter.slug),
    summary: chapterSummary(source),
    notebook: notebooks.has(`${chapter.slug}.ipynb`) ? `${chapter.slug}.ipynb` : null,
  });
  localLinks.push(...rendered.links);
}

for (const [index, chapter] of chapters.entries()) {
  const base = prefix(chapter.route);
  const nav = [[chapters[index - 1], 'Previous chapter'], [chapters[index + 1], 'Next chapter']];
  const page = `<div class="reader">
    <aside class="sidebar"><details open><summary>Published chapters</summary><nav aria-label="Chapters">${chapters.map((item) => moduleLink(item, base, chapter.slug)).join('')}</nav></details></aside>
    <div class="reading"><header class="reading-bar"><div class="breadcrumb"><a href="${base}./#modules">Chapters</a><span aria-hidden="true">/</span><span>Module ${chapter.number}</span></div>
    ${chapter.notebook ? `<div class="actions"><a class="primary" href="${base}${routes.get(`notebooks/${chapter.notebook}`)}">Open notebook</a><a href="${base}notebooks/${chapter.notebook}" download>Download .ipynb</a></div>` : ''}</header>
    <article class="prose">${chapter.html}</article>
    <nav class="pagination" aria-label="Adjacent chapters">${nav.map(([item, label]) => item
      ? `<a href="${base}${item.route}"><small>${label}</small>${escapeHtml(item.title)}</a>`
      : '<span></span>').join('')}</nav></div>
  </div>`;
  await write(`${chapter.route}index.html`, layout(`${chapter.title} | ${brand}`, chapter.route, page));
}

const labs = [];
for (const name of [...notebooks].sort()) {
  const file = `notebooks/${name}`;
  const route = routes.get(file);
  const base = prefix(route);
  const notebook = JSON.parse(await read(file));
  const chapter = chapters.find((item) => item.notebook === name);
  const title = chapter?.title ?? name.slice(0, -6);
  const language = notebook.metadata?.language_info?.name ?? notebook.metadata?.kernelspec?.language ?? 'python';
  const ids = new Set();
  const cells = notebook.cells.map((cell) => {
    const source = sourceText(cell.source);
    if (cell.cell_type === 'markdown') {
      const rendered = renderMarkdown(source, file, route, ids);
      localLinks.push(...rendered.links);
      return `<section>${rendered.html}</section>`;
    }
    if (cell.cell_type === 'code') {
      const code = highlight.getLanguage(language)
        ? highlight.highlight(source, { language }).value
        : escapeHtml(source);
      return `<section class="cell"><pre><code>${code}</code></pre>${(cell.outputs ?? []).map(renderOutput).join('')}</section>`;
    }
    return `<pre><code>${escapeHtml(source)}</code></pre>`;
  }).join('');
  labs.push({ title, route, chapter });
  const startsWithHeading = notebook.cells[0]?.cell_type === 'markdown'
    && /^#\s+\S/m.test(sourceText(notebook.cells[0].source).trimStart().split('\n')[0]);
  await write(`${route}index.html`, layout(`Notebook · ${title} | ${brand}`, route,
    `<div class="lab"><header class="reading-bar"><div class="breadcrumb"><a href="${base}./#notebooks">Notebooks</a><span aria-hidden="true">/</span><span>${chapter ? `Module ${chapter.number}` : 'Notebook preview'}</span></div>
    <div class="actions">${chapter ? `<a href="${base}${chapter.route}">Read chapter</a>` : ''}<a class="primary" href="${base}${file}" download>Download .ipynb</a></div></header>
    <article class="prose">${startsWithHeading ? '' : `<h1>${escapeHtml(title)}</h1>`}${cells}</article></div>`));
}

const firstChapter = chapters[0];
const cards = chapters.map((chapter) => `<li class="module-card" data-module data-search="${escapeHtml(`Module ${chapter.number} ${chapter.title} ${chapter.summary} ${chapter.headings.map(({ title }) => title).join(' ')}`)}">
  <a class="card-chapter" href="${chapter.route}"><span class="module-number">MODULE ${chapter.number}</span>
  <h3>${escapeHtml(chapter.title)}</h3><p class="chapter-summary">${escapeHtml(chapter.summary)}</p>
  <span class="read-chapter">Read chapter</span></a>
  ${chapter.notebook ? `<a class="lab-link" href="${routes.get(`notebooks/${chapter.notebook}`)}" aria-label="Open companion notebook for ${escapeHtml(chapter.title)}"><span>Companion notebook</span><span class="notebook-availability">Hands-on lab</span></a>` : ''}
</li>`).join('');
const roadmap = phases.map((phase) => `<article class="phase-card">
  <div class="phase-heading"><span>Phase ${phase.number}</span><small>${phase.range}</small></div>
  <h3>${phase.title}</h3><p>${phase.description}</p>
</article>`).join('');
await write('index.html', layout(`${brand} from Scratch`, '', `<div class="home">
  <section class="hero"><div class="hero-copy">
    <p class="eyebrow">A 36-module research masterclass</p>
    <h1>Build a model that knows <span>when to decide.</span></h1>
    <p class="lead">Start with logits and uncertainty. Build a Laya-style decision architecture on ModernBERT. Then train, calibrate, challenge, and extend it to vision.</p>
    <div class="hero-actions"><a class="primary" href="#roadmap">Explore the roadmap</a>${firstChapter ? `<a class="secondary" href="#modules">Read published chapters</a>` : ''}</div>
    <div class="hero-meta" aria-label="Course contents"><span><strong>36</strong> modules</span><span><strong>6</strong> phases</span><span><strong>${notebooks.size}</strong> labs available</span></div>
  </div><div class="decision-demo" aria-label="Illustrative decision model output">
    <div class="demo-input"><span>State</span><strong>Red Nike running shoes</strong></div>
    <div class="demo-question"><span>Question</span><strong>Which product category?</strong></div>
    <div class="demo-model"><span>ModernBERT</span><i></i><span>Decision layers</span></div>
    <div class="demo-result"><div><strong>Sports shoes</strong><span>92%</span></div><div class="probability"><i style="width:92%"></i></div></div>
    <p>Illustrative output · not a measured result</p>
  </div></section>
  <section class="promise" aria-label="Course outcome"><p class="eyebrow eyebrow-dark">The system we will build</p><h2>Language understanding in. Calibrated action out.</h2>
    <div class="pipeline"><span>State + question + options</span><b>ModernBERT</b><b>Decision Transformer</b><span>Score + Act / Escalate</span></div>
  </section>
  <section id="roadmap" class="library"><div class="section-top"><div><p class="eyebrow eyebrow-dark">The complete journey</p><h2>Six phases, one working model</h2></div></div>
    <div class="phase-grid">${roadmap}</div>
  </section>
  <section class="research"><div><p class="eyebrow">The central experiment</p><h2>Does RLCD actually help?</h2><p>We will hold architecture and data constant, change the training objective, and report null results as honestly as wins.</p></div>
    <div class="variant-grid"><span><b>A</b>Cross-entropy</span><span><b>B</b>Proper scoring loss</span><span><b>C</b>Complete RLCD</span><span><b>D</b>RLCD + distillation</span></div>
  </section>
  <section id="modules" class="library module-index"><div class="section-top module-index-top"><div class="module-index-intro"><p class="eyebrow eyebrow-dark">Available now</p><h2>Published chapters</h2>
    <p class="section-copy">Start with the foundations, then follow the sequence into decision theory and model architecture. Search by topic whenever you need to jump to a specific idea.</p>
    ${firstChapter ? `<a class="start-course" href="${firstChapter.route}">Start with Module ${firstChapter.number}</a>` : ''}</div>
    <div class="module-index-tools"><span class="chapter-count"><strong>${chapters.length}</strong> of 36 modules published</span>
    <label class="search" hidden><span class="visually-hidden">Search published chapters by title or topic</span><input type="search" placeholder="Search chapters and topics" autocomplete="off" aria-keyshortcuts="/"><kbd aria-hidden="true">/</kbd></label></div></div>
    <p class="search-empty" hidden role="status">No chapters match your search.</p><ol class="module-grid">${cards}</ol>
  </section>
  <section id="notebooks" class="library"><div class="section-top"><div><p class="eyebrow eyebrow-dark">Run the ideas</p><h2>Notebooks</h2></div></div>
    <ul class="lab-list">${labs.map(({ title, route }) => `<li><a href="${route}">${escapeHtml(title)}</a></li>`).join('')}</ul>
  </section>
</div>`));

for (const { target, file } of localLinks) {
  const output = routes.has(target) ? `${routes.get(target)}index.html` : target;
  try {
    await readFile(new URL(output, dist));
  } catch (error) {
    throw new Error(`Broken local reference in ${file}: ${target}`, { cause: error });
  }
}
console.log(`Built ${chapters.length} chapters and ${labs.length} notebook previews.`);
