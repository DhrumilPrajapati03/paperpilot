// Renders the small Markdown subset that LLM answers use. Builds DOM nodes from
// text only, so nothing in an answer can inject HTML.

const INLINE = /\*\*(.+?)\*\*|`([^`]+)`|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)|\[?arXiv:\s?(\d{4}\.\d{4,5})(?:v\d+)?\]?/g;

// Papers are full of LaTeX. This covers simple inline maths such as $1.6 \times$, not real typesetting.
const SYMBOLS = { times: "×", approx: "≈", sim: "~", leq: "≤", le: "≤", geq: "≥", ge: "≥", pm: "±", cdot: "·", rightarrow: "→", to: "→", "%": "%" };
const plainMaths = (text) =>
  text.replace(/\$([^$\n]*\\[^$\n]*)\$/g, (_, maths) => maths.replace(/\\([a-zA-Z]+|%)/g, (whole, name) => SYMBOLS[name] ?? whole).replace(/\s+/g, " ").trim());

function link(text, href, className) {
  const a = document.createElement("a");
  a.href = href;
  a.textContent = text;
  a.target = "_blank";
  a.rel = "noopener";
  if (className) a.className = className;
  return a;
}

function wrap(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function appendInline(parent, text) {
  let end = 0;
  for (const match of text.matchAll(INLINE)) {
    parent.append(text.slice(end, match.index));
    const [whole, bold, code, label, url, paper] = match;
    if (bold) parent.append(wrap("strong", bold));
    else if (code) parent.append(wrap("code", code));
    else if (url) parent.append(link(label, url));
    else parent.append(link(`arXiv:${paper}`, `https://arxiv.org/abs/${paper}`, "cite"));
    end = match.index + whole.length;
  }
  parent.append(text.slice(end));
}

export function renderMarkdown(text) {
  const root = document.createDocumentFragment();
  let block = null; // The open paragraph or list

  const open = (tag) => {
    if (block?.localName !== tag) {
      block = document.createElement(tag);
      root.append(block);
    }
    return block;
  };

  for (const raw of plainMaths(text).split("\n")) {
    const line = raw.trim();
    const heading = line.match(/^#{1,6}\s+(.*)/);
    const bullet = line.match(/^[-*•]\s+(.*)/);
    const number = line.match(/^(\d+)[.)]\s+(.*)/);

    if (!line) {
      // A blank line ends a paragraph, but models often put one between list items
      if (block?.localName === "p") block = null;
    } else if (heading) {
      block = null;
      const h = document.createElement("h3");
      appendInline(h, heading[1]);
      root.append(h);
    } else if (bullet || number) {
      const list = open(bullet ? "ul" : "ol");
      if (number && !list.childElementCount) list.start = Number(number[1]);
      const item = document.createElement("li");
      appendInline(item, bullet ? bullet[1] : number[2]);
      list.append(item);
    } else {
      const paragraph = open("p");
      if (paragraph.hasChildNodes()) paragraph.append(" ");
      appendInline(paragraph, line);
    }
  }
  return root;
}
