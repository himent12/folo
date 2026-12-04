// The landing page, built from README.md sections found by heading.
import type { MarkdownIt, Token } from 'markdown-it';
import { NAV, REPO_URL, slugFor } from './config.ts';
import { ICONS } from './layout.ts';
import { relUrl } from './links.ts';
import { attr, escapeHtml, inlineText, sections as extractSections, type ParsedPage, type Section as SearchSection } from './markdown.ts';

interface Section { id: string; title: string; tokens: Token[] }
export interface Landing { main: string; anchors: Set<string>; description: string; sections: SearchSection[] }

function splitSections(tokens: Token[], level: string): { intro: Token[]; sections: Section[] } {
  const sections: Section[] = [], intro: Token[] = [];
  let cur = intro;
  for (let i = 0; i < tokens.length; i++) {
    const t = tokens[i];
    if (t.type === 'heading_open' && t.tag === level) {
      sections.push({ id: attr(t, 'id'), title: inlineText(tokens[i + 1]).trim(), tokens: (cur = []) });
      i += 2;
    } else if (t.type === 'heading_open' && t.tag === 'h1') i += 2;
    else cur.push(t);
  }
  return { intro, sections };
}

function blocks(tokens: Token[]): Token[][] {
  const out: Token[][] = [];
  let depth = 0, cur: Token[] = [];
  for (const t of tokens) {
    cur.push(t);
    if ((depth += t.nesting) === 0) { out.push(cur); cur = []; }
  }
  return out;
}

const isType = (b: Token[], type: string) => b[0]?.type === type;
const dims = (img: Token) => { const w = attr(img, 'width'), h = attr(img, 'height'); return w && h ? ` width="${w}" height="${h}"` : ''; };
const plainText = (tokens: Token[]) =>
  extractSections(tokens, '').map((s) => (s.title ? `${s.title} ${s.text}` : s.text)).join(' ').replace(/\s+/g, ' ').trim();

function imageOf(b: Token[]): Token | null {
  if (!isType(b, 'paragraph_open')) return null;
  const kids = b[1]?.children?.filter((c) => !(c.type === 'text' && !c.content.trim())) ?? [];
  return kids.length === 1 && kids[0].type === 'image' ? kids[0] : null;
}

function sectionEntries(s: Section, anchors: Set<string>): SearchSection[] {
  const parts = extractSections(s.tokens, s.title);
  parts[0].id = s.id;
  return parts.filter((p) => p.id === s.id || anchors.has(p.id));
}

export function renderLanding(md: MarkdownIt, page: ParsedPage, slug: string): Landing {
  const render = (tokens: Token[]) => md.renderer.render(tokens, md.options, {});
  const { intro, sections } = splitSections(page.tokens, 'h2');
  const need = (title: string) => {
    const s = sections.find((x) => x.title === title);
    if (!s) throw new Error(`README.md: the landing page needs a "## ${title}" section`);
    return s;
  };
  const anchors = new Set<string>();
  const section = (s: Section, cls: string, body: string, eyebrow = '') => {
    anchors.add(s.id);
    return `<section class="l-section ${cls}" id="${s.id}" aria-labelledby="${s.id}-h">\n  <div class="l-section-head">${eyebrow ? `<p class="eyebrow">${escapeHtml(eyebrow)}</p>` : ''}<h2 id="${s.id}-h">${escapeHtml(s.title)}</h2></div>\n  ${body}\n</section>`;
  };
  const addSubAnchors = (s: Section) => { for (const t of s.tokens) if (t.type === 'heading_open' && attr(t, 'id')) anchors.add(attr(t, 'id')); };

  const introBlocks = blocks(intro), lead = introBlocks.find((b) => isType(b, 'paragraph_open'));
  if (!lead) throw new Error('README.md: the landing page needs an opening paragraph');
  const kids = (lead[1].children ?? []).filter((c) => !(c.type === 'text' && c.content === ''));
  const hasStrong = kids[0]?.type === 'strong_open' && kids[2]?.type === 'strong_close';
  const eyebrow = hasStrong ? kids[1].content.replace(/\.$/, '') : '';
  const plain = (hasStrong ? kids.slice(3) : kids)
    .map((c) => (c.type === 'text' || c.type === 'code_inline' ? c.content : c.type === 'softbreak' ? ' ' : '')).join('').trim();
  const colon = plain.indexOf(':'), headline = colon > 0 ? plain.slice(0, colon) : plain, leadRest = colon > 0 ? plain.slice(colon + 1).trim() : '';
  const features = introBlocks.find((b) => isType(b, 'bullet_list_open'));
  const status = introBlocks.find((b) => isType(b, 'blockquote_open'));

  const [numbers, world, quick, studio, desktop, agent, projectStatus, docsTable] = [
    'Why FOLO: the numbers', 'World models', 'Quickstart', 'FOLO Studio', 'FOLO Desktop', 'Use FOLO from an agent', 'Project status', 'Docs',
  ].map(need);

  const studioShot = blocks(studio.tokens).map(imageOf).find(Boolean);
  if (!studioShot) throw new Error('README.md: "## FOLO Studio" needs a screenshot');
  const heroShot = `<figure class="hero-shot"><img src="${attr(studioShot, 'src')}" alt="${escapeHtml(inlineText(studioShot))}"${dims(studioShot)} fetchpriority="high"></figure>`;
  const hero = `<section class="hero" aria-labelledby="hero-title">
  <div class="hero-text">
    ${eyebrow ? `<p class="eyebrow eyebrow-strong">${escapeHtml(eyebrow)}</p>` : ''}
    <h1 id="hero-title">${escapeHtml(headline)}</h1>
    ${leadRest ? `<p class="hero-lead">${escapeHtml(leadRest.charAt(0).toUpperCase() + leadRest.slice(1))}</p>` : ''}
    <div class="hero-actions">
      <a class="btn btn-primary" href="${relUrl(slug, slugFor('docs/QUICKSTART.md'))}">Get started ${ICONS.arrowRight}</a>
      <a class="btn" href="${relUrl(slug, slugFor('docs/CLI.md'))}">CLI reference</a>
      <a class="btn btn-ghost" href="${REPO_URL}">${ICONS.github} GitHub</a>
    </div>
    ${status ? `<div class="hero-status">${render(status.slice(1, -1))}</div>` : ''}
  </div>
  ${heroShot}
</section>`;

  const featureCards = features
    ? `<ul class="features" aria-label="Highlights">${blocks(features.slice(1, -1)).map((li) => `<li class="feature">${render(li.slice(1, -1))}</li>`).join('')}</ul>` : '';

  addSubAnchors(numbers);
  const numbersHtml = section(numbers, 'l-numbers', `<div class="l-prose prose">${render(numbers.tokens)}</div>`, 'Benchmarks');
  addSubAnchors(world);
  const worldHtml = section(world, 'l-world', `<div class="l-prose prose">${render(world.tokens)}</div>`, 'Simulation');
  addSubAnchors(quick);
  const quickHtml = section(quick, 'l-quick', `<div class="l-prose prose">${render(quick.tokens)}</div>`, 'Get started');

  const appSections: SearchSection[] = [];
  const app = (s: Section, name: string, href: string, shotIndex: number) => {
    const bs = blocks(s.tokens), shots = bs.map(imageOf).filter((x): x is Token => !!x), shot = shots[Math.min(shotIndex, shots.length - 1)];
    const at = bs.findIndex((b) => isType(b, 'paragraph_open') && !imageOf(b));
    if (!shot || at < 0) throw new Error(`README.md: "## ${s.title}" needs a screenshot and a paragraph`);
    const para = [...bs[at], ...(/:\s*$/.test(inlineText(bs[at][1])) && bs[at + 1] && isType(bs[at + 1], 'bullet_list_open') ? bs[at + 1] : [])];
    anchors.add(s.id);
    appSections.push({ id: s.id, title: s.title, text: plainText(para) });
    return `<article class="app-card" id="${s.id}" aria-labelledby="${s.id}-h">\n  <img src="${attr(shot, 'src')}" alt="${escapeHtml(inlineText(shot))}"${dims(shot)} loading="lazy" decoding="async">\n  <div class="app-card-body">\n    <h3 id="${s.id}-h">${escapeHtml(s.title)}</h3>\n    <div class="prose">${render(para)}</div>\n    <a class="more" href="${href}">${escapeHtml(name)} README ${ICONS.external}</a>\n  </div>\n</article>`;
  };
  const appsHtml = `<section class="l-section l-apps" aria-labelledby="apps-h">\n  <div class="l-section-head"><p class="eyebrow">Apps</p><h2 id="apps-h">Studio and Desktop</h2></div>\n  <div class="apps">${app(studio, 'Studio', `${REPO_URL}/blob/main/web/README.md`, 1)}${app(desktop, 'Desktop', `${REPO_URL}/blob/main/apps/desktop/README.md`, 0)}</div>\n</section>`;

  const ab = blocks(agent.tokens), agentPara = ab.find((b) => isType(b, 'paragraph_open')), agentCode = ab.find((b) => isType(b, 'fence'));
  const agentHtml = section(agent, 'l-agent', `<div class="l-prose prose">${agentPara ? render(agentPara) : ''}${agentCode ? render(agentCode) : ''}<p><a class="more" href="${relUrl(slug, slugFor('docs/AGENT_COOKBOOK.md'))}">Agent cookbook ${ICONS.arrowRight}</a> <a class="more" href="${relUrl(slug, slugFor('docs/MCP.md'))}">MCP reference ${ICONS.arrowRight}</a></p></div>`, 'Agents');

  const blurbs = new Map<string, string>();
  const rows = blocks(docsTable.tokens).find((b) => isType(b, 'table_open')) ?? [];
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].type !== 'tr_open') continue;
    const cells = rows.slice(i).filter((t) => t.type === 'inline').slice(0, 2);
    const href = cells[0]?.children?.find((c) => c.type === 'link_open') && attr(cells[0].children!.find((c) => c.type === 'link_open')!, 'href');
    if (href && cells[1]) blurbs.set(href, inlineText(cells[1]));
  }
  const docsTextParts: string[] = [];
  const docsHtml = `<section class="l-section l-docs" id="${docsTable.id}" aria-labelledby="${docsTable.id}-h">\n  <div class="l-section-head"><p class="eyebrow">Documentation</p><h2 id="${docsTable.id}-h">Explore the docs</h2></div>\n  <div class="doc-groups">${NAV.map((g) => {
    docsTextParts.push(g.title);
    return `<div class="doc-group"><h3>${escapeHtml(g.title)}</h3><ul>${g.pages.map((p) => {
      const href = relUrl(slug, slugFor(p.src)), blurb = blurbs.get(href);
      docsTextParts.push(blurb ? `${p.label} ${blurb}` : p.label);
      return `<li><a href="${href}"><span class="doc-link-label">${escapeHtml(p.label)}</span>${blurb ? `<span class="doc-link-blurb">${escapeHtml(blurb)}</span>` : ''}</a></li>`;
    }).join('')}</ul></div>`;
  }).join('')}</div>\n</section>`;
  anchors.add(docsTable.id);

  const statusHtml = section(projectStatus, 'l-status', `<div class="l-prose prose">${render(projectStatus.tokens)}</div>`, 'Status');
  const indexedSections: SearchSection[] = [
    { id: '', title: page.title, text: plainText([...lead, ...(features ?? []), ...(status ?? [])]) },
    ...sectionEntries(numbers, anchors),
    ...sectionEntries(world, anchors),
    ...sectionEntries(quick, anchors),
    ...appSections,
    { id: agent.id, title: agent.title, text: plainText([...(agentPara ?? []), ...(agentCode ?? [])]) },
    { id: docsTable.id, title: 'Explore the docs', text: docsTextParts.join(' ').replace(/\s+/g, ' ').trim() },
    { id: projectStatus.id, title: projectStatus.title, text: plainText(projectStatus.tokens) },
  ];

  return {
    main: `<div class="landing">\n${hero}\n${featureCards}\n${numbersHtml}\n${worldHtml}\n${quickHtml}\n${appsHtml}\n${agentHtml}\n${docsHtml}\n${statusHtml}\n</div>`,
    anchors, description: plain, sections: indexedSections,
  };
}
