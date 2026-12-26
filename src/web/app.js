import { askChecked, askQuick, getHealth, getPapers, getSummary, onKeyNeeded, saveKey, sendFeedback } from "./api.js";
import { renderMarkdown } from "./markdown.js";

const $ = (id) => document.getElementById(id);

const HINTS = {
  quick: "Searches once and starts writing right away.",
  checked: "Checks each passage and searches again if needed. Takes a minute or two.",
};
const SUMMARY_LABELS = { tldr: "In short", problem: "Problem", method: "Method", results: "Results", limitations: "Limitations" };

let papers = [];
let running = null; // AbortController of the question being answered

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const bareId = (id) => id.replace(/v\d+$/, "");
const findPaper = (id) => papers.find((paper) => bareId(paper.arxiv_id) === bareId(id));
const shortTitle = (title) => title.split(":")[0].trim();
const formatDate = (iso) => new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });

/* Library */

function paperCard(paper) {
  const card = el(
    "button",
    { type: "button", className: "paper stamped" },
    el("span", { className: "stamp" }, `arXiv:${paper.arxiv_id}`),
    el(
      "span",
      { className: "paper-text" },
      el("span", { className: "paper-title" }, paper.title),
      el("span", { className: "paper-authors" }, paper.authors.join(", ")),
    ),
  );
  card.addEventListener("click", () => openPaper(paper));
  return el("li", {}, card);
}

function showPapers() {
  const words = $("filter").value.toLowerCase().split(/\s+/).filter(Boolean);
  const matches = papers.filter((paper) => {
    const text = [paper.title, ...paper.authors, ...paper.categories, paper.arxiv_id].join(" ").toLowerCase();
    return words.every((word) => text.includes(word));
  });
  $("papers").replaceChildren(...matches.map(paperCard));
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
      const question = templates[i](`“${shortTitle(paper.title)}”`);
      const button = el("button", { type: "button" }, question);
      button.addEventListener("click", () => ask(question));
      return el("li", {}, button);
    }),
  );
  $("starters").hidden = !ready.length;
}

async function loadLibrary() {
  try {
    const result = await getPapers();
    papers = result.papers;
    $("library-title").textContent = result.total === 1 ? "1 paper" : `${result.total} papers`;
    $("filter-field").hidden = papers.length < 6;
    $("library-note").hidden = papers.length > 0;
    $("library-note").textContent = "No papers yet. Run the arxiv_paper_ingestion pipeline in Airflow, then reload this page.";
    showPapers();
    showStarters();
  } catch (error) {
    $("library-note").textContent = `The papers could not be loaded. ${error.message}`;
    $("library-note").hidden = false;
  }
}

async function loadStatus() {
  const names = { database: "The paper database", opensearch: "Search", ollama: "The language model" };
  try {
    const { services } = await getHealth();
    const down = Object.keys(services).filter((name) => services[name].status !== "healthy");
    $("status").textContent = down.length ? `${down.map((name) => names[name] ?? name).join(" and ")}: not available` : "";
  } catch (error) {
    $("status").textContent = error.message;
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
    $("question").value = `In “${shortTitle(paper.title)}”, `;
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
    if (!paper) return el("li", {}, `arXiv:${id}`, pdf);
    const title = el("button", { type: "button" }, paper.title);
    title.addEventListener("click", () => openPaper(paper));
    return el("li", {}, title, pdf);
  });
  return el("section", { className: "sources" }, el("h3", {}, urls.length === 1 ? "Source" : "Sources"), el("ul", {}, ...items));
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

function showDetails(entry, result, seconds) {
  const mode = result.search_mode === "hybrid" ? "keyword and meaning search" : "keyword search";
  const passages = result.chunks_used === 1 ? "1 passage" : `${result.chunks_used} passages`;
  const found = result.chunks_used ? `Found by ${mode}, ${passages}, ${seconds} s` : `Nothing relevant found, ${seconds} s`;
  entry.stamp.textContent = found;
  entry.body.append(...(result.sources?.length ? [sourceList(result.sources)] : []));

  const after = el("div", { className: "after" });
  if (result.reasoning_steps?.length) {
    const steps = result.reasoning_steps.map((step) => el("li", {}, step));
    if (result.rewritten_query) steps.push(el("li", {}, `Searched again for: ${result.rewritten_query}`));
    after.append(el("details", {}, el("summary", {}, "How this was checked"), el("ol", {}, ...steps)));
  }
  if (result.trace_id) after.append(feedbackButtons(result.trace_id));
  if (after.hasChildNodes()) entry.body.append(after);
  entry.body.append(el("p", { className: "found hint" }, found));
}

function addEntry(question) {
  const prose = el("div", { className: "prose" });
  const stamp = el("p", { className: "stamp" });
  const body = el("div", { className: "entry-body" }, el("h2", {}, question), prose);
  const root = el("article", { className: "entry sheet stamped" }, stamp, body);
  $("thread").append(root);
  return { root, stamp, body, prose };
}

async function ask(question) {
  if (running) return;
  const mode = document.querySelector("[name=mode]:checked").value;
  const request = { query: question, ...readSettings() };
  const controller = (running = new AbortController());
  const started = performance.now();
  const elapsed = () => Math.round((performance.now() - started) / 1000);

  $("welcome").hidden = true;
  $("ask").hidden = true;
  $("stop").hidden = false;
  const entry = addEntry(question);
  const waiting = el("p", { className: "working" });
  const tick = () => {
    waiting.textContent = `${mode === "quick" ? "Searching your papers" : "Searching and checking passages"}, ${elapsed()} s`;
  };
  tick();
  entry.prose.append(waiting);
  entry.root.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  $("announcer").textContent = "Working on your answer.";
  const timer = setInterval(tick, 1000);

  try {
    let result = {};
    if (mode === "checked") {
      result = await askChecked(request, controller.signal);
    } else {
      let text = "";
      for await (const event of askQuick(request, controller.signal)) {
        if (event.sources) result = { ...result, ...event };
        if (event.chunk) {
          text += event.chunk;
          entry.prose.replaceChildren(renderMarkdown(text));
        }
        if (event.done) result.answer = event.answer;
      }
      if (result.answer === undefined) throw new Error("The answer was cut off before it finished.");
    }
    entry.prose.replaceChildren(renderMarkdown(result.answer));
    showDetails(entry, { chunks_used: 0, ...result }, elapsed());
    $("announcer").textContent = "The answer is ready.";
  } catch (error) {
    const stopped = error.name === "AbortError";
    waiting.remove();
    const retry = el("button", { type: "button", className: "secondary" }, "Ask again");
    retry.addEventListener("click", () => {
      if (running) return;
      entry.root.remove();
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
  }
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
  running?.abort();
  $("question").focus();
});
$("filter").addEventListener("input", showPapers);
$("passages").addEventListener("input", () => { $("passages-value").textContent = $("passages").value; });

const showHint = () => { $("mode-hint").textContent = HINTS[document.querySelector("[name=mode]:checked").value]; };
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

loadStatus();
loadLibrary();
