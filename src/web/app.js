import { askChecked, askQuick, getHealth, getPapers, getSummary, onKeyNeeded, saveKey, searchPassages, sendFeedback } from "./api.js";
import { renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);

const HINTS = {
  quick: "Searches once and starts writing right away.",
  checked: "Checks each passage and searches again if needed. Takes a minute or two.",
};
const SUMMARY_LABELS = { tldr: "In short", problem: "Problem", method: "Method", results: "Results", limitations: "Limitations" };

let papers = [];
let running = null; // { id, controller } of the question being answered

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const bareId = (id) => id.replace(/v\d+$/, "");
const findPaper = (id) => papers.find((paper) => bareId(paper.arxiv_id) === bareId(id));
/** The title without its subtitle, cut at a word when it is still long. */
function shortTitle(title, limit = 60) {
  const main = title.split(/:|\?\s/)[0].trim();
  return main.length <= limit ? main : `${main.slice(0, limit + 1).replace(/[\s,;-]+\S*$/, "")}…`;
}
const formatDate = (iso) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;
const quoted = (paper) => `“${shortTitle(paper.title)}”`;

/* Library */

// The most common primary categories get their own tile pattern; the rest share the last one
const PATTERNS = 4;
let categories = []; // [name, number of papers], most common first

function tile(paper, tag = "span") {
  const rank = categories.findIndex(([name]) => name === paper.categories[0]);
  const node = el(tag, { className: `tile p${rank < 0 ? PATTERNS : Math.min(rank, PATTERNS)}` });
  node.classList.toggle("abstract-only", !paper.pdf_processed);
  return node;
}

function paperRow(paper) {
  const title = el("button", { type: "button", className: "title-link" }, paper.title);
  title.addEventListener("click", () => openPaper(paper));
  const text = el("div", {}, title, el("span", { className: "authors-line" }, paper.authors.join(", ")));
  return el(
    "tr",
    {},
    el("th", { scope: "row" }, el("div", { className: "with-tile" }, tile(paper), text)),
    el("td", {}, paper.categories.join(", ")),
    el("td", {}, formatDate(paper.published_date)),
    el("td", {}, paper.pdf_processed ? "Full text" : "Abstract only"),
  );
}

function showPapers() {
  const words = $("filter").value.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = papers.filter((paper) => {
    const text = [paper.title, ...paper.authors, ...paper.categories, paper.arxiv_id].join(" ").toLowerCase();
    return words.every((word) => text.includes(word));
  });
  $("papers").replaceChildren(...matches.map(paperRow));
  $("library-table").hidden = !matches.length;
  if (papers.length) {
    $("library-note").textContent = "No paper matches this filter.";
    $("library-note").hidden = matches.length > 0;
  }
}

function showStarters() {
  // Papers without PDF text are only searchable by abstract, so suggest the others first
  const ready = [...papers].sort((a, b) => b.pdf_processed - a.pdf_processed).slice(0, 3);
  const templates = [(t) => `What problem does ${t} address?`, (t) => `How does ${t} work?`, (t) => `What are the main results of ${t}?`];
  $("starters").replaceChildren(
    ...ready.map((paper, i) => {
      const question = templates[i](quoted(paper));
      const button = el("button", { type: "button" }, question);
      button.addEventListener("click", () => ask(question));
      return el("li", {}, button);
    }),
  );
  $("starters").hidden = !ready.length;
}

/** Fills the "How an answer is made" diagram with the papers that are really stored. */
function showFlow(total) {
  $("flow-library").textContent = `${plural(total, "paper")} fetched from arXiv`;
  $("flow-categories").replaceChildren(
    ...categories.slice(0, PATTERNS).map(([name, count], rank) => {
      const button = el("button", { type: "button" }, el("span", { className: `tile p${rank}` }), name, el("span", { className: "count" }, count));
      button.setAttribute("aria-label", `Show the ${plural(count, "paper")} in ${name}`);
      button.addEventListener("click", () => {
        $("filter").value = name;
        showPapers();
        location.hash = "#/library";
      });
      return el("li", {}, button);
    }),
  );
  const shown = papers.slice(0, 40);
  $("flow-papers").replaceChildren(
    ...shown.map((paper) => {
      const button = Object.assign(tile(paper, "button"), { type: "button", title: paper.title });
      button.setAttribute("aria-label", paper.title);
      button.addEventListener("click", () => openPaper(paper));
      return button;
    }),
  );
  const partial = shown.filter((paper) => !paper.pdf_processed).length;
  $("flow-legend").textContent = partial ? "Faded tiles have only an abstract to search." : "";
}

async function loadLibrary() {
  try {
    const result = await getPapers();
    papers = result.papers;
    const counts = new Map();
    for (const { categories: [name] } of papers) counts.set(name, (counts.get(name) ?? 0) + 1);
    categories = [...counts].sort((a, b) => b[1] - a[1]);
    $("library-title").textContent = result.total ? plural(result.total, "paper") : "Library";
    $("filter-field").hidden = papers.length < 6;
    $("library-note").hidden = papers.length > 0;
    $("library-note").textContent = "No papers yet. Run the arxiv_paper_ingestion pipeline in Airflow, then reload this page.";
    showPapers();
    showStarters();
    showFlow(result.total);
  } catch (error) {
    $("library-note").textContent = `The papers could not be loaded. ${error.message}`;
    $("library-note").hidden = false;
    $("status").textContent = $("library-note").textContent;
  }
}

async function loadStatus() {
  const names = { database: "Paper database", opensearch: "Search", ollama: "Language model" };
  try {
    const { services } = await getHealth();
    const states = Object.entries(names).filter(([key]) => services[key]);
    const isUp = (key) => services[key].status === "healthy";
    $("services").replaceChildren(
      ...states.map(([key, name]) => el("li", { className: isUp(key) ? "up" : "down" }, name, el("span", {}, isUp(key) ? "Ready" : "Not available"))),
    );
    const down = states.filter(([key]) => !isUp(key)).map(([, name]) => name);
    $("status").textContent = down.length ? `Not available right now: ${down.join(", ").toLowerCase()}. Answers may fail.` : "";
  } catch (error) {
    $("status").textContent = error.message;
  }
}

/* Passage search */

let searchRequest = null;

/** Turns text with <mark> tags from the search engine into nodes, without parsing HTML. */
function marked(text) {
  return text.split(/<mark>(.*?)<\/mark>/s).map((part, i) => (i % 2 ? el("mark", {}, part) : part));
}

function hitItem(hit) {
  const paper = findPaper(hit.arxiv_id);
  const title = el(paper ? "button" : "span", { className: "title-link" }, hit.title);
  if (paper) {
    title.type = "button";
    title.addEventListener("click", () => openPaper(paper));
  }
  const pieces = hit.highlights?.chunk_text ?? [(hit.chunk_text ?? hit.abstract ?? "").slice(0, 300)];
  const quote = el("blockquote", {}, ...pieces.flatMap((piece, i) => [...(i ? [" … "] : []), ...marked(piece)]));
  const full = hit.chunk_text && el("details", {}, el("summary", {}, "Read the whole passage"), el("p", {}, hit.chunk_text));
  const heading = el("div", {}, title, hit.section_name ? el("span", { className: "authors-line" }, hit.section_name) : "");
  return el("li", { className: "card" }, el("div", { className: "with-tile" }, paper ? tile(paper) : "", heading), quote, full || "");
}

async function searchFor(query) {
  searchRequest?.abort();
  const request = (searchRequest = new AbortController());
  $("search-note").textContent = "Searching…";
  $("hits").replaceChildren();
  try {
    const { categories: only, use_hybrid } = readSettings();
    const result = await searchPassages({ query, size: 10, use_hybrid, categories: only }, request.signal);
    const how = result.search_mode === "hybrid" ? "by keyword and meaning" : "by keyword";
    $("search-note").textContent = result.hits.length
      ? `Best ${plural(result.hits.length, "passage")}, found ${how}`
      : "No passage matches. Try fewer or more general words.";
    $("hits").replaceChildren(...result.hits.map(hitItem));
  } catch (error) {
    if (error.name !== "AbortError") $("search-note").textContent = `The search failed. ${error.message}`;
  }
}

/* Paper details */

let summaryRequest = null;

function openPaper(paper) {
  $("paper-stamp").textContent = `arXiv:${paper.arxiv_id}  [${paper.categories[0]}]  ${formatDate(paper.published_date)}`;
  $("paper-title").textContent = paper.title;
  $("paper-authors").textContent = paper.authors.join(", ");
  $("paper-abstract").textContent = paper.abstract;
  $("paper-pdf").href = `https://arxiv.org/pdf/${paper.arxiv_id}`;
  $("paper-note").textContent = paper.pdf_processed ? "" : "Only the title and abstract of this paper can be searched.";
  $("paper-summary").replaceChildren();
  $("paper-summarize").disabled = false;
  $("paper-summarize").onclick = () => summarize(paper);
  $("paper-ask").onclick = () => {
    $("paper").close();
    location.hash = "#/";
    show("home");
    $("question").value = `In ${quoted(paper)}, `;
    $("question").focus();
  };
  $("paper").showModal();
  $("paper").scrollTop = 0;
}

async function summarize(paper) {
  const target = $("paper-summary");
  summaryRequest = new AbortController();
  $("paper-summarize").disabled = true;
  target.replaceChildren(el("p", { className: "working" }, "Reading the paper. This takes about 20 seconds or more."));
  try {
    const { summary } = await getSummary(paper.arxiv_id, summaryRequest.signal);
    const list = el("dl", { className: "summary" });
    for (const [field, label] of Object.entries(SUMMARY_LABELS)) {
      if (summary[field] && !/^not stated\.?$/i.test(summary[field])) list.append(el("dt", {}, label), el("dd", {}, summary[field]));
    }
    target.replaceChildren(list, el("p", { className: "hint" }, "Written by the language model, which can get details wrong. Check the PDF."));
  } catch (error) {
    if (error.name === "AbortError") return;
    target.replaceChildren(el("p", { className: "problem" }, `${error.message.replace(/\.$/, "")}. Try again in a moment.`));
    $("paper-summarize").disabled = false;
  }
}

/* Questions and answers */

function readSettings() {
  const categories = $("categories").value.split(",").map((c) => c.trim()).filter(Boolean);
  return { top_k: Number($("passages").value), use_hybrid: $("hybrid").checked, categories: categories.length ? categories : null };
}

function sourceList(urls) {
  const items = urls.map((url) => {
    const id = url.split("/pdf/")[1].replace(/\.pdf$/, "");
    const paper = findPaper(id);
    const pdf = el("a", { href: url, target: "_blank", rel: "noopener" }, "PDF");
    pdf.setAttribute("aria-label", `PDF of ${paper?.title ?? id}`);
    if (!paper) return el("li", { className: "card" }, el("div", { className: "with-tile" }, el("div", {}, `arXiv:${id}`)), pdf);
    const title = el("button", { type: "button", className: "title-link" }, paper.title);
    title.addEventListener("click", () => openPaper(paper));
    const text = el("div", {}, title, el("span", { className: "authors-line" }, paper.authors.join(", ")));
    return el("li", { className: "card" }, el("div", { className: "with-tile" }, tile(paper), text), pdf);
  });
  return el("section", { className: "sources" }, el("h2", {}, urls.length === 1 ? "Source" : "Sources"), el("ul", {}, ...items));
}

function feedbackButtons(traceId) {
  const box = el("div", { className: "feedback" }, "Was this helpful?");
  for (const [label, score] of [["Yes", 1], ["No", 0]]) {
    const button = el("button", { type: "button", className: "quiet" }, label);
    button.addEventListener("click", async () => {
      try {
        await sendFeedback(traceId, score);
        box.textContent = "Feedback saved.";
      } catch {
        box.textContent = "Feedback could not be saved.";
      }
    });
    box.append(button);
  }
  return box;
}

/* The path an answer took, drawn as connected steps */

const AGENT_STEPS = [
  [/^Validated query scope \(score: (\d+)/, (m) => ["Checked the topic", `${m[1]} out of 100`]],
  [/^Retrieved documents \((\d+)/, (m) => ["Searched the papers", m[1] === "1" ? "Once" : `${m[1]} times`]],
  [/^Graded documents \((\d+)/, (m) => ["Checked the passages", `${m[1]} relevant`]],
  [/^Rewritten query/, (_, result) => ["Reworded the question", result.rewritten_query ?? ""]],
  [/^Generated answer/, () => ["Wrote the answer", ""]],
  [/^Declined/, () => ["Declined to answer", ""]],
];

function stepsOf(result) {
  if (result.reasoning_steps?.length) {
    return result.reasoning_steps.map((step) => {
      for (const [pattern, describe] of AGENT_STEPS) {
        const match = step.match(pattern);
        if (match) return describe(match, result);
      }
      return [step, ""];
    });
  }
  const how = result.search_mode === "hybrid" ? "by keyword and meaning" : "by keyword";
  if (!result.chunks_used) return [["Searched the papers", "Nothing relevant found"]];
  return [["Searched the papers", `${plural(result.chunks_used, "passage")}, ${how}`], ["Wrote the answer", ""]];
}

function trail(steps, { seconds, active = false } = {}) {
  const items = steps.map(([label, detail], i) => {
    const last = i === steps.length - 1;
    const note = last && seconds !== undefined ? [detail, `${seconds} s in total`].filter(Boolean).join(", ") : detail;
    return el("li", { className: last && active ? "active" : "" }, el("span", {}, label), el("small", {}, note));
  });
  return el("ol", { className: "trail" }, ...items);
}

/* Recent questions are kept in this browser, so finished answers survive a reload */

const STORE = "paperpilot-recent";
const KEEP = 20;
const entries = new Map(); // id -> { question, mode, result, seconds, root }

function readStore() {
  try {
    return JSON.parse(localStorage.getItem(STORE)) ?? [];
  } catch {
    return [];
  }
}

function writeStore() {
  const finished = [...entries].filter(([, entry]) => entry.result).slice(-KEEP);
  try {
    localStorage.setItem(STORE, JSON.stringify(finished.map(([id, { question, mode, result, seconds }]) => ({ id, question, mode, result, seconds }))));
  } catch {
    // Storage is full or blocked; the answers still work until the page is closed
  }
}

function showRecent() {
  const current = location.hash;
  $("recent").hidden = !entries.size;
  $("recent-list").replaceChildren(
    ...[...entries].reverse().map(([id, entry]) => {
      const link = el("a", { href: `#/a/${id}`, title: entry.question }, entry.question);
      if (current === `#/a/${id}`) link.setAttribute("aria-current", "page");
      if (running?.id === id) link.className = "busy";
      return el("li", {}, link);
    }),
  );
}

function buildEntry(entry) {
  entry.path = el("div", {});
  entry.prose = el("div", { className: "prose" });
  entry.root = el("article", { className: "entry" }, el("h1", {}, entry.question), entry.path, entry.prose);
  if (entry.result) finishEntry(entry);
}

function finishEntry(entry) {
  const { result, seconds } = entry;
  entry.path.replaceChildren(trail(stepsOf(result), { seconds }));
  entry.prose.replaceChildren(renderMarkdown(result.answer));
  if (result.sources?.length) entry.root.append(sourceList(result.sources));
  if (result.trace_id) entry.root.append(feedbackButtons(result.trace_id));
}

async function ask(question) {
  if (running) return;
  const mode = document.querySelector("[name=mode]:checked").value;
  const request = { query: question, ...readSettings() };
  const id = Date.now().toString(36);
  const controller = new AbortController();
  const entry = { question, mode };
  running = { id, controller };
  buildEntry(entry);
  entries.set(id, entry);
  const started = performance.now();
  const elapsed = () => Math.round((performance.now() - started) / 1000);

  $("ask").hidden = true;
  $("stop").hidden = false;
  location.hash = `#/a/${id}`;
  show("answer", id);
  $("announcer").textContent = "Working on your answer.";

  let done = []; // Steps that have really finished
  let now = mode === "quick" ? "Searching the papers" : "Searching and checking passages";
  const tick = () => entry.path.replaceChildren(trail([...done, [now, `${elapsed()} s`]], { active: true }));
  tick();
  const timer = setInterval(tick, 1000);

  try {
    let result = {};
    if (mode === "checked") {
      result = await askChecked(request, controller.signal);
    } else {
      let text = "";
      for await (const event of askQuick(request, controller.signal)) {
        if (event.sources) {
          result = { ...result, ...event };
          if (event.chunks_used) {
            done = stepsOf(result).slice(0, 1);
            now = "Writing the answer";
            tick();
          }
        }
        if (event.chunk) {
          text += event.chunk;
          entry.prose.replaceChildren(renderMarkdown(text));
        }
        if (event.done) result.answer = event.answer;
      }
      if (result.answer === undefined) throw new Error("The answer was cut off before it finished.");
    }
    clearInterval(timer);
    Object.assign(entry, { result: { chunks_used: 0, ...result }, seconds: elapsed() });
    finishEntry(entry);
    writeStore();
    $("announcer").textContent = "The answer is ready.";
  } catch (error) {
    const stopped = error.name === "AbortError";
    entry.path.replaceChildren();
    const retry = el("button", { type: "button", className: "secondary" }, "Ask again");
    retry.addEventListener("click", () => {
      if (running) return;
      entries.delete(id);
      ask(question);
    });
    const message = stopped ? "You stopped this answer." : error.message;
    entry.prose.append(el("div", { className: "problem" }, el("p", {}, el("strong", {}, stopped ? "Stopped" : "No answer"), ` ${message}`), retry));
    $("announcer").textContent = message;
  } finally {
    clearInterval(timer);
    running = null;
    $("ask").hidden = false;
    $("stop").hidden = true;
    showRecent();
  }
}

/* Views. The address holds the view, so Back and Forward work. */

function show(view, id) {
  const entry = entries.get(id);
  document.body.dataset.view = view;
  $("view-ask").hidden = !["home", "answer"].includes(view);
  $("view-library").hidden = view !== "library";
  $("view-search").hidden = view !== "search";
  $("headline").hidden = $("home-more").hidden = view !== "home";
  if (entry) {
    if (!entry.root) buildEntry(entry);
    if (entry.root.parentNode !== $("answer")) $("answer").replaceChildren(entry.root);
  } else {
    $("answer").replaceChildren();
  }
  const titles = { library: "Library", search: "Passages", answer: entry?.question };
  document.title = titles[view] ? `${titles[view]} | PaperPilot` : "PaperPilot";
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  showRecent();
}

function route() {
  const { hash } = location;
  if (hash && !hash.startsWith("#/")) return; // The skip link
  const [, view, id] = hash.split("/");
  if (view === "library" || view === "search") show(view);
  else if (view === "a" && entries.has(id)) show("answer", id);
  else show("home");
  scrollTo(0, 0);
}

/* Events */

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || running) return;
  $("question").value = "";
  ask(question);
});

$("question").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey) return;
  event.preventDefault();
  // Enter also confirms a word in Japanese, Chinese and Korean input; 229 covers Safari
  if (event.isComposing || event.keyCode === 229) return;
  $("composer").requestSubmit();
});

$("stop").addEventListener("click", () => {
  running?.controller.abort();
  $("question").focus();
});
$("filter").addEventListener("input", showPapers);
$("passages").addEventListener("input", () => { $("passages-value").textContent = $("passages").value; });

$("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const query = $("search-query").value.trim();
  if (query) searchFor(query);
});

$("recent-clear").addEventListener("click", () => {
  for (const id of [...entries.keys()]) if (id !== running?.id) entries.delete(id);
  writeStore();
  if (document.body.dataset.view === "answer" && !running) location.hash = "#/";
  showRecent();
});

const showHint = () => {
  const { value } = document.querySelector("[name=mode]:checked");
  $("mode-hint").textContent = HINTS[value];
  document.body.dataset.mode = value;
  $("flow-check-note").textContent = value === "quick" ? "Skipped by Quick. Choose Checked to turn it on." : "An agent asks, before anything is written:";
};
document.querySelectorAll("[name=mode]").forEach((input) => input.addEventListener("change", showHint));
showHint();

const paperDialog = $("paper");
paperDialog.querySelector("[data-close]").addEventListener("click", () => paperDialog.close());
paperDialog.addEventListener("close", () => summaryRequest?.abort());
if (!("closedBy" in HTMLDialogElement.prototype)) {
  // Safari: close when the click lands outside the dialog
  paperDialog.addEventListener("click", (event) => {
    if (event.target !== paperDialog) return;
    const box = paperDialog.getBoundingClientRect();
    const inside = event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
    if (!inside) paperDialog.close();
  });
}

let keyPrompt = null;
onKeyNeeded(() => {
  // Several requests can fail at once; they all wait for the same prompt
  keyPrompt ??= new Promise((resolve) => {
    const dialog = $("key-dialog");
    dialog.addEventListener("cancel", (event) => event.preventDefault());
    $("key-form").addEventListener("submit", () => {
      saveKey($("key").value);
      $("key").value = "";
      keyPrompt = null;
      resolve();
    }, { once: true });
    dialog.showModal();
  });
  return keyPrompt;
});

addEventListener("hashchange", route);

for (const { id, ...entry } of readStore()) entries.set(id, entry);
loadStatus();
// Stored answers show their papers' titles, so the library comes first
loadLibrary().finally(route);
