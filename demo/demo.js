import { enableHighlights } from "./highlights.js";

const source = document.querySelector(".source").href;
const main = document.querySelector("main");
const contents = document.querySelector("#sections");
const menu = document.querySelector("#contents");
const focus = document.querySelector("#focus");
const theme = document.querySelector("#theme");
const wide = matchMedia("(min-width: 1220px)");

function setTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  theme.setAttribute("aria-pressed", dark);
}

function showContents(show) {
  contents.hidden = !show;
  menu.setAttribute("aria-expanded", show);
}

const savedTheme = localStorage.getItem("dynamikoa-theme");
setTheme(savedTheme ? savedTheme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches);
theme.onclick = () => {
  setTheme(theme.getAttribute("aria-pressed") !== "true");
  localStorage.setItem("dynamikoa-theme", document.documentElement.dataset.theme);
};
menu.onclick = () => showContents(contents.hidden);
wide.onchange = () => showContents(wide.matches && !document.body.classList.contains("reading"));
focus.onclick = () => {
  const reading = document.body.classList.toggle("reading");
  focus.setAttribute("aria-pressed", reading);
  showContents(wide.matches && !reading);
};
document.querySelector("#hint button").onclick = () => document.querySelector("#hint").remove();
document.addEventListener("click", event => {
  if (!wide.matches && !menu.contains(event.target)) showContents(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !contents.hidden && !wide.matches) {
    showContents(false);
    menu.focus();
  }
});

// Parse the versioned paper in an inert template. Only import article markup.
function articleFrom(html) {
  const template = document.createElement("template");
  template.innerHTML = html;
  const paper = template.content.querySelector("article.ltx_document");
  if (!paper) throw new Error("Missing arXiv article");
  for (const object of paper.querySelectorAll("object")) {
    const img = template.content.ownerDocument.createElement("img");
    img.setAttribute("src", object.getAttribute("data"));
    img.id = object.id;
    img.width = object.getAttribute("width");
    img.height = object.getAttribute("height");
    img.alt = "Attention visualization";
    img.className = object.className;
    object.replaceWith(img);
  }
  const tags = new Set(("article div section p span a cite h1 h2 h3 h4 h5 h6 sup ul li figure figcaption img " +
    "table thead tbody tr th td math mi mo mn mtext mrow msub msup msubsup mfrac mphantom msqrt semantics annotation").split(" "));
  const attrs = new Set(("id class href alt src width height rowspan colspan display alttext " +
    "mathvariant encoding intent lspace rspace stretchy").split(" "));
  for (const el of [paper, ...paper.querySelectorAll("*")]) {
    if (!tags.has(el.localName)) {
      el.remove();
      continue;
    }
    for (const name of el.getAttributeNames()) {
      if (!attrs.has(name)) el.removeAttribute(name);
    }
    if (el.hasAttribute("href")) {
      const href = el.getAttribute("href");
      if (href === "mailto:") el.href = "mailto:" + el.textContent.trim();
      else if (!href.startsWith("#") && !href.startsWith("https://")) el.removeAttribute("href");
    }
    if (el.hasAttribute("src")) {
      const url = new URL(el.getAttribute("src"), source);
      if (el.localName === "img" && url.href.startsWith(source + "/")) {
        el.src = url.href;
        el.style.aspectRatio = `${el.width} / ${el.height}`;
      } else el.removeAttribute("src");
    }
  }
  return paper;
}

function frontMatter(paper) {
  // Keep the permissions notice visible without treating it as a source paragraph.
  const notice = paper.querySelector("#p1");
  document.querySelector("footer").prepend(notice);
  const authors = paper.querySelector(".ltx_authors");
  const names = document.createElement("div");
  names.className = "byline";
  for (const person of authors.querySelectorAll(".ltx_personname")) {
    const name = document.createElement("span");
    name.textContent = person.firstChild.textContent.trim();
    names.append(name);
  }
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Author details";
  authors.replaceWith(names, details);
  details.append(summary, authors);
}

function navigate(paper) {
  const sections = [...paper.querySelectorAll(":scope > .ltx_abstract, :scope > section")];
  const links = sections.map(section => {
    const link = document.createElement("a");
    link.href = "#" + section.id;
    link.textContent = section.querySelector(".ltx_title").textContent.trim();
    contents.append(link);
    return link;
  });
  function markCurrent() {
    const index = sections.findLastIndex(section => section.getBoundingClientRect().top <= 105);
    const active = links[Math.max(0, index)];
    if (active.hasAttribute("aria-current")) return;
    contents.querySelector("[aria-current]")?.removeAttribute("aria-current");
    active.setAttribute("aria-current", "location");
  }
  menu.disabled = false;
  showContents(wide.matches && !document.body.classList.contains("reading"));
  addEventListener("scroll", markCurrent);
  document.getElementById(location.hash.slice(1))?.scrollIntoView();
  markCurrent();
}

async function loadPaper() {
  const response = await fetch(source, { credentials: "omit", signal: AbortSignal.timeout(20000) });
  if (!response.ok) throw new Error(`arXiv returned ${response.status}`);
  const paper = articleFrom(await response.text());
  frontMatter(paper);
  main.append(paper);
  navigate(paper);
  await enableHighlights(paper);
}

loadPaper().catch(error => {
  console.error(error);
  const status = document.querySelector("#status");
  if (main.querySelector("article")) {
    status.firstChild.textContent = "Couldn’t load the highlights. ";
    document.querySelector("#hint")?.remove();
  }
  status.hidden = false;
});
