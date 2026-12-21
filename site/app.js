(function () {
  "use strict";

  const PAGE_SIZE = 100;
  const COMMON_VENUE_MIN = 5;
  const NO_VENUE = "none";
  const SORTS = ["newest", "oldest", "title"];
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const CODE_LABEL = /code|implementation/i;
  const README_URL = "https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning#papers";

  const el = {
    q: document.getElementById("q"),
    topic: document.getElementById("topic"),
    venue: document.getElementById("venue"),
    sort: document.getElementById("sort"),
    code: document.getElementById("code"),
    reset: document.getElementById("reset"),
    years: document.getElementById("years"),
    count: document.getElementById("count"),
    papers: document.getElementById("papers"),
    more: document.getElementById("more"),
    stats: document.getElementById("stats"),
  };

  const state = { q: "", year: "", topic: "", venue: "", code: false, sort: "newest" };
  let papers = [];
  let years = [];
  let topicLabels = new Map();
  let venueValues = new Set();
  let yearButtons = new Map();
  let shown = PAGE_SIZE;

  function normalize(text) {
    return text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  }

  function formatDate(iso) {
    const [year, month, day] = iso.split("-").map(Number);
    return `${day} ${MONTHS[month - 1]} ${year}`;
  }

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function prepare(paper) {
    const links = paper.links || [];
    paper.links = links;
    paper.topics = (paper.topics || []).filter((topic) => topicLabels.has(topic));
    paper.year = paper.date.slice(0, 4);
    paper.hasCode = links.some((link) => CODE_LABEL.test(link.label));
    paper.search = normalize(
      [paper.title, paper.authors, paper.venue || "", paper.year]
        .concat(
          links.map((link) => link.label),
          paper.topics.map((topic) => topicLabels.get(topic))
        )
        .join(" ")
    );
    return paper;
  }

  function tokens() {
    return normalize(state.q).split(/\s+/).filter(Boolean);
  }

  function matches(paper, words) {
    if (state.code && !paper.hasCode) return false;
    if (state.topic && !paper.topics.includes(state.topic)) return false;
    if (state.venue === NO_VENUE && paper.venue) return false;
    if (state.venue && state.venue !== NO_VENUE && paper.venue_name !== state.venue) return false;
    return words.every((word) => paper.search.includes(word));
  }

  function sorted(list) {
    if (state.sort === "oldest") return list.slice().reverse();
    if (state.sort === "title") {
      return list.slice().sort((a, b) => a.title.localeCompare(b.title, "en", { sensitivity: "base" }));
    }
    return list;
  }

  // Marks the parts of a title that match the search words. Falls back to
  // plain text when normalizing changes the length, since the offsets found in
  // the normalized title would then not line up with the original.
  function titleNodes(title, words) {
    const haystack = normalize(title);
    if (!words.length || haystack.length !== title.length) return [document.createTextNode(title)];

    const ranges = [];
    for (const word of words) {
      let start = haystack.indexOf(word);
      while (start !== -1) {
        ranges.push([start, start + word.length]);
        start = haystack.indexOf(word, start + word.length);
      }
    }
    ranges.sort((a, b) => a[0] - b[0]);

    const nodes = [];
    let position = 0;
    for (const [start, end] of ranges) {
      if (end <= position) continue;
      const from = Math.max(start, position);
      if (from > position) nodes.push(document.createTextNode(title.slice(position, from)));
      nodes.push(node("mark", "", title.slice(from, end)));
      position = end;
    }
    if (position < title.length) nodes.push(document.createTextNode(title.slice(position)));
    return nodes;
  }

  // After a click on a label far down the list, the new results start at the top of the list.
  function showFromTop() {
    update(true);
    const top = document.querySelector("main").offsetTop;
    if (window.scrollY > top) window.scrollTo({ top });
  }

  function paperItem(paper, words) {
    const item = node("li", "paper");

    const heading = node("h2", "paper-title");
    const link = node("a");
    link.href = paper.url;
    link.append(...titleNodes(paper.title, words));
    heading.append(link);
    item.append(heading);

    const meta = node("p", "paper-meta");
    meta.append(node("span", "", paper.authors));
    const time = node("time", "", formatDate(paper.date));
    time.dateTime = paper.date;
    meta.append(time);
    if (paper.venue) {
      const venue = node("button", "venue", paper.venue);
      venue.type = "button";
      venue.title = `Show only ${paper.venue_name} papers`;
      venue.addEventListener("click", () => {
        state.venue = paper.venue_name;
        showFromTop();
      });
      meta.append(venue);
    }
    item.append(meta);

    if (paper.topics.length) {
      const list = node("ul", "paper-topics");
      for (const topic of paper.topics) {
        const label = topicLabels.get(topic);
        const button = node("button", "topic", label);
        button.type = "button";
        button.title = `Show only papers on this topic: ${label}`;
        button.setAttribute("aria-pressed", String(state.topic === topic));
        button.addEventListener("click", () => {
          state.topic = state.topic === topic ? "" : topic;
          showFromTop();
        });
        const entry = node("li");
        entry.append(button);
        list.append(entry);
      }
      item.append(list);
    }

    if (paper.links.length) {
      const list = node("ul", "paper-links");
      for (const extra of paper.links) {
        const entry = node("li");
        const anchor = node("a", "", extra.label);
        anchor.href = extra.url;
        entry.append(anchor);
        list.append(entry);
      }
      item.append(list);
    }
    return item;
  }

  function renderYears(counts) {
    const max = Math.max(1, ...years.map((year) => counts.get(year) || 0));
    for (const year of years) {
      const button = yearButtons.get(year);
      const count = counts.get(year) || 0;
      const active = state.year === year;
      button.querySelector(".year-bar").style.height = `${Math.round((count / max) * 100)}%`;
      button.querySelector(".year-count").textContent = count;
      button.setAttribute("aria-pressed", String(active));
      button.setAttribute("aria-label", `${year}: ${count} ${count === 1 ? "paper" : "papers"}`);
      button.disabled = count === 0 && !active;
    }
  }

  function writeUrl() {
    const params = new URLSearchParams();
    if (state.q.trim()) params.set("q", state.q.trim());
    if (state.year) params.set("year", state.year);
    if (state.topic) params.set("topic", state.topic);
    if (state.venue) params.set("venue", state.venue);
    if (state.code) params.set("code", "1");
    if (state.sort !== "newest") params.set("sort", state.sort);
    const query = params.toString();
    history.replaceState(null, "", query ? `?${query}` : location.pathname);
  }

  function readUrl() {
    const params = new URLSearchParams(location.search);
    const year = params.get("year") || "";
    const topic = params.get("topic") || "";
    const venue = params.get("venue") || "";
    const sort = params.get("sort") || "";
    state.q = params.get("q") || "";
    state.year = years.includes(year) ? year : "";
    state.topic = topicLabels.has(topic) ? topic : "";
    state.venue = venueValues.has(venue) ? venue : "";
    state.code = params.get("code") === "1";
    state.sort = SORTS.includes(sort) ? sort : "newest";
  }

  function syncControls() {
    if (el.q.value !== state.q) el.q.value = state.q;
    el.topic.value = state.topic;
    el.venue.value = state.venue;
    el.sort.value = state.sort;
    el.code.checked = state.code;
  }

  // Redraws everything from the state. `resetPage` goes back to the first
  // page of results, which every change other than "Show more" wants.
  function update(resetPage) {
    if (resetPage) shown = PAGE_SIZE;
    syncControls();

    const words = tokens();
    const base = papers.filter((paper) => matches(paper, words));
    const counts = new Map();
    for (const paper of base) counts.set(paper.year, (counts.get(paper.year) || 0) + 1);
    renderYears(counts);

    const list = sorted(state.year ? base.filter((paper) => paper.year === state.year) : base);
    const visible = list.slice(0, shown);
    el.papers.replaceChildren(...visible.map((paper) => paperItem(paper, words)));

    const filtered = Boolean(words.length || state.year || state.topic || state.venue || state.code);
    if (!list.length) {
      el.count.textContent = "No papers match these filters.";
    } else if (filtered) {
      el.count.textContent = `${list.length} of ${papers.length} papers`;
    } else {
      el.count.textContent = `${papers.length} papers`;
    }
    el.reset.hidden = !filtered;

    const remaining = list.length - visible.length;
    el.more.hidden = remaining <= 0;
    el.more.textContent = `Show ${Math.min(PAGE_SIZE, remaining)} more`;

    writeUrl();
  }

  function buildTopics(topics) {
    const counts = new Map();
    for (const paper of papers) {
      for (const topic of paper.topics) counts.set(topic, (counts.get(topic) || 0) + 1);
    }
    let optgroup;
    for (const topic of topics) {
      if (!counts.has(topic.key)) continue;
      if (!optgroup || optgroup.label !== topic.group) {
        optgroup = document.createElement("optgroup");
        optgroup.label = topic.group;
        el.topic.append(optgroup);
      }
      optgroup.append(new Option(`${topic.label} (${counts.get(topic.key)})`, topic.key));
    }
  }

  function buildVenues() {
    const counts = new Map();
    let without = 0;
    for (const paper of papers) {
      if (paper.venue) counts.set(paper.venue_name, (counts.get(paper.venue_name) || 0) + 1);
      else without += 1;
    }
    const entries = Array.from(counts.entries());
    const common = entries.filter(([, count]) => count >= COMMON_VENUE_MIN).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    const others = entries.filter(([, count]) => count < COMMON_VENUE_MIN).sort((a, b) => a[0].localeCompare(b[0]));

    function group(label, items) {
      if (!items.length) return;
      const optgroup = document.createElement("optgroup");
      optgroup.label = label;
      for (const [name, count] of items) {
        const option = new Option(`${name} (${count})`, name);
        optgroup.append(option);
      }
      el.venue.append(optgroup);
    }

    group("Most listed", common);
    group("Other venues", others);
    if (without) el.venue.append(new Option(`No venue listed (${without})`, NO_VENUE));
    venueValues = new Set(counts.keys());
    if (without) venueValues.add(NO_VENUE);
  }

  function buildYears() {
    years = Array.from(new Set(papers.map((paper) => paper.year))).sort();
    for (const year of years) {
      const button = node("button", "year");
      button.type = "button";
      const track = node("span", "year-track");
      track.append(node("span", "year-bar"));
      button.append(node("span", "year-count"), track, node("span", "year-label", year));
      button.addEventListener("click", () => {
        state.year = state.year === year ? "" : year;
        update(true);
      });
      yearButtons.set(year, button);
      el.years.append(button);
    }
  }

  function buildStats() {
    document.getElementById("stat-papers").textContent = papers.length;
    document.getElementById("stat-venues").textContent = papers.filter((paper) => paper.venue).length;
    document.getElementById("stat-code").textContent = papers.filter((paper) => paper.hasCode).length;
    document.getElementById("stat-years").textContent =
      years.length > 1 ? `${years[0]}–${years[years.length - 1]}` : years[0] || "";
    el.stats.hidden = false;
  }

  function bindControls() {
    el.q.addEventListener("input", () => {
      state.q = el.q.value;
      update(true);
    });
    el.topic.addEventListener("change", () => {
      state.topic = el.topic.value;
      update(true);
    });
    el.venue.addEventListener("change", () => {
      state.venue = el.venue.value;
      update(true);
    });
    el.sort.addEventListener("change", () => {
      state.sort = el.sort.value;
      update(true);
    });
    el.code.addEventListener("change", () => {
      state.code = el.code.checked;
      update(true);
    });
    el.reset.addEventListener("click", () => {
      Object.assign(state, { q: "", year: "", topic: "", venue: "", code: false });
      update(true);
    });
    el.more.addEventListener("click", () => {
      shown += PAGE_SIZE;
      update(false);
    });
    document.getElementById("filters").addEventListener("submit", (event) => event.preventDefault());
    document.addEventListener("keydown", (event) => {
      const target = event.target;
      const typing = target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName));
      if (event.key === "/" && !typing && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        el.q.focus();
        el.q.select();
      }
    });
    window.addEventListener("popstate", () => {
      readUrl();
      update(true);
    });
  }

  function showLoadError() {
    el.count.textContent = "";
    el.count.append("The paper list could not be loaded. Reload the page, or read the list in the ");
    const link = node("a", "", "README on GitHub");
    link.href = README_URL;
    el.count.append(link, ".");
  }

  async function start() {
    let data;
    try {
      const response = await fetch("papers.json");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      data = await response.json();
    } catch (error) {
      console.error(error);
      showLoadError();
      return;
    }
    topicLabels = new Map((data.topics || []).map((topic) => [topic.key, topic.label]));
    papers = data.papers.map(prepare);
    buildTopics(data.topics || []);
    buildVenues();
    buildYears();
    buildStats();
    bindControls();
    readUrl();
    update(true);
  }

  start();
})();
