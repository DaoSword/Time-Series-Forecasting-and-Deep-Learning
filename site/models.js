(function () {
  "use strict";

  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const SORTS = ["newest", "oldest", "name", "largest", "smallest"];
  const FORECASTS = ["Point", "Intervals", "Quantiles", "Samples", "Distribution"];
  // The `commercial_use` values of the data, with the key used in the URL and the label shown.
  const USES = [
    { key: "allowed", value: "Allowed", label: "Commercial use allowed" },
    { key: "limited", value: "Limited", label: "Commercial use limited" },
    { key: "none", value: "Not allowed", label: "Non-commercial" },
    { key: "api", value: "API only", label: "API only" },
  ];
  // For each sortable column: the sort a first click gives, and the one a second click gives.
  const COLUMN_SORTS = {
    name: ["name", "name"],
    released: ["newest", "oldest"],
    parameters: ["largest", "smallest"],
  };
  const ASCENDING = ["name", "oldest", "smallest"];
  const README_URL = "https://github.com/DaoSword/Time-Series-Forecasting-and-Deep-Learning#foundation-model-comparison";

  const el = {
    q: document.getElementById("q"),
    use: document.getElementById("use"),
    forecast: document.getElementById("forecast"),
    sort: document.getElementById("sort"),
    multivariate: document.getElementById("multivariate"),
    covariates: document.getElementById("covariates"),
    reset: document.getElementById("reset"),
    count: document.getElementById("count"),
    scroll: document.getElementById("table-scroll"),
    table: document.getElementById("models"),
    stats: document.getElementById("stats"),
    headers: Array.from(document.querySelectorAll("[data-sort-key]")),
  };
  const columnCount = el.table.querySelectorAll("thead th").length;

  const state = { q: "", use: "", forecast: "", multivariate: false, covariates: false, sort: "newest" };
  let models = [];

  function normalize(text) {
    return text.normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  }

  function formatMonth(released) {
    const [year, month] = released.split("-").map(Number);
    return `${MONTHS[month - 1]} ${year}`;
  }

  function node(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function prepare(model) {
    model.links = model.links || [];
    model.use = USES.find((use) => use.value === model.commercial_use);
    model.multivariate = model.inputs.startsWith("Multivariate");
    model.covariates = model.inputs.endsWith("covariates");
    model.search = normalize(
      [
        model.name,
        model.organization,
        formatMonth(model.released),
        model.architecture,
        model.parameters,
        model.data,
        model.inputs,
        model.output,
        model.license,
        model.use.label,
        model.note || "",
      ].join(" ")
    );
    return model;
  }

  function matches(model, words) {
    if (state.use && model.use.key !== state.use) return false;
    if (state.forecast && model.output !== state.forecast) return false;
    if (state.multivariate && !model.multivariate) return false;
    if (state.covariates && !model.covariates) return false;
    return words.every((word) => model.search.includes(word));
  }

  function byName(a, b) {
    return a.name.localeCompare(b.name, "en", { sensitivity: "base", numeric: true });
  }

  // Models whose size is not disclosed go last in both directions.
  function bySize(direction) {
    return (a, b) => {
      if (a.parameters_max === null || b.parameters_max === null) {
        return (a.parameters_max === null) - (b.parameters_max === null) || byName(a, b);
      }
      return direction * (a.parameters_max - b.parameters_max) || byName(a, b);
    };
  }

  function sorted(list) {
    const copy = list.slice();
    switch (state.sort) {
      case "oldest":
        return copy.sort((a, b) => a.released.localeCompare(b.released) || byName(a, b));
      case "name":
        return copy.sort(byName);
      case "largest":
        return copy.sort(bySize(-1));
      case "smallest":
        return copy.sort(bySize(1));
      default:
        return copy.sort((a, b) => b.released.localeCompare(a.released) || byName(a, b));
    }
  }

  // The cell holds one wrapper, so that the narrow layout can put the column
  // name beside the content whatever the content is made of.
  function cell(label, ...content) {
    const td = node("td");
    td.dataset.label = label;
    const body = node("div", "cell");
    body.append(...content);
    td.append(body);
    return td;
  }

  // Text between backticks in a note is shown as code.
  function noteNodes(note) {
    return note.split("`").map((part, index) => (index % 2 ? node("code", "", part) : document.createTextNode(part)));
  }

  function modelRows(model) {
    const body = node("tbody", "model");
    const row = node("tr");

    const head = node("th", "model-cell");
    head.scope = "row";
    const name = node("a", "model-name", model.name);
    name.href = model.url;
    head.append(name, node("span", "model-org", model.organization));

    const released = node("time", "", formatMonth(model.released));
    released.dateTime = model.released;

    const links = node("ul", "model-links");
    for (const link of model.links) {
      const item = node("li");
      const anchor = node("a", "", link.label);
      anchor.href = link.url;
      item.append(anchor);
      links.append(item);
    }

    row.append(
      head,
      cell("Released", released),
      cell("Architecture", model.architecture),
      cell("Parameters", model.parameters),
      cell("Pretraining data", model.data),
      cell("Inputs", model.inputs),
      cell("Forecast", model.output),
      cell("License", node("span", "license", model.license), node("span", `badge use-${model.use.key}`, model.use.label)),
      cell("Links", links)
    );
    body.append(row);

    if (model.note) {
      const noteRow = node("tr", "model-note");
      const noteCell = node("td");
      noteCell.colSpan = columnCount;
      const text = node("p");
      text.append(node("span", "note-label", "Note"), ...noteNodes(model.note));
      noteCell.append(text);
      noteRow.append(noteCell);
      body.append(noteRow);
    }
    return body;
  }

  function renderHeaders() {
    for (const header of el.headers) {
      const sorts = COLUMN_SORTS[header.dataset.sortKey];
      const active = sorts.includes(state.sort);
      header.setAttribute("aria-sort", !active ? "none" : ASCENDING.includes(state.sort) ? "ascending" : "descending");
    }
  }

  function writeUrl() {
    const params = new URLSearchParams();
    if (state.q.trim()) params.set("q", state.q.trim());
    if (state.use) params.set("use", state.use);
    if (state.forecast) params.set("forecast", state.forecast.toLowerCase());
    if (state.multivariate) params.set("multivariate", "1");
    if (state.covariates) params.set("covariates", "1");
    if (state.sort !== "newest") params.set("sort", state.sort);
    const query = params.toString();
    history.replaceState(null, "", query ? `?${query}` : location.pathname);
  }

  function readUrl() {
    const params = new URLSearchParams(location.search);
    const use = params.get("use") || "";
    const forecast = (params.get("forecast") || "").toLowerCase();
    const sort = params.get("sort") || "";
    state.q = params.get("q") || "";
    state.use = USES.some((entry) => entry.key === use) ? use : "";
    state.forecast = FORECASTS.find((value) => value.toLowerCase() === forecast) || "";
    state.multivariate = params.get("multivariate") === "1";
    state.covariates = params.get("covariates") === "1";
    state.sort = SORTS.includes(sort) ? sort : "newest";
  }

  function syncControls() {
    if (el.q.value !== state.q) el.q.value = state.q;
    el.use.value = state.use;
    el.forecast.value = state.forecast;
    el.sort.value = state.sort;
    el.multivariate.checked = state.multivariate;
    el.covariates.checked = state.covariates;
  }

  // Redraws everything from the state.
  function update() {
    syncControls();

    const words = normalize(state.q).split(/\s+/).filter(Boolean);
    const list = sorted(models.filter((model) => matches(model, words)));

    for (const body of el.table.querySelectorAll("tbody")) body.remove();
    el.table.append(...list.map(modelRows));
    el.scroll.hidden = !list.length;
    renderHeaders();

    const filtered = Boolean(words.length || state.use || state.forecast || state.multivariate || state.covariates);
    if (!list.length) {
      el.count.textContent = "No models match these filters.";
    } else if (filtered) {
      el.count.textContent = `${list.length} of ${models.length} models`;
    } else {
      el.count.textContent = `${models.length} models`;
    }
    el.reset.hidden = !filtered;

    writeUrl();
  }

  function buildOptions() {
    for (const use of USES) {
      const count = models.filter((model) => model.use === use).length;
      if (count) el.use.append(new Option(`${use.label} (${count})`, use.key));
    }
    for (const forecast of FORECASTS) {
      const count = models.filter((model) => model.output === forecast).length;
      if (count) el.forecast.append(new Option(`${forecast} (${count})`, forecast));
    }
  }

  function buildStats() {
    const years = models.map((model) => model.released.slice(0, 4)).sort();
    const first = years[0];
    const last = years[years.length - 1];
    document.getElementById("stat-models").textContent = models.length;
    document.getElementById("stat-weights").textContent = models.filter((model) => model.use.key !== "api").length;
    document.getElementById("stat-commercial").textContent = models.filter((model) => model.use.key === "allowed").length;
    document.getElementById("stat-years").textContent = first === last ? first : `${first}–${last}`;
    el.stats.hidden = false;
  }

  function bindControls() {
    el.q.addEventListener("input", () => {
      state.q = el.q.value;
      update();
    });
    for (const key of ["use", "forecast", "sort"]) {
      el[key].addEventListener("change", () => {
        state[key] = el[key].value;
        update();
      });
    }
    for (const key of ["multivariate", "covariates"]) {
      el[key].addEventListener("change", () => {
        state[key] = el[key].checked;
        update();
      });
    }
    for (const header of el.headers) {
      const [first, second] = COLUMN_SORTS[header.dataset.sortKey];
      header.querySelector("button").addEventListener("click", () => {
        state.sort = state.sort === first ? second : first;
        update();
      });
    }
    el.reset.addEventListener("click", () => {
      Object.assign(state, { q: "", use: "", forecast: "", multivariate: false, covariates: false });
      update();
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
      update();
    });
  }

  function showLoadError() {
    el.count.textContent = "";
    el.count.append("The models could not be loaded. Reload the page, or read the table in the ");
    const link = node("a", "", "README on GitHub");
    link.href = README_URL;
    el.count.append(link, ".");
  }

  async function start() {
    let data;
    try {
      const response = await fetch("models.json");
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      data = await response.json();
    } catch (error) {
      console.error(error);
      showLoadError();
      return;
    }
    models = data.models.map(prepare);
    buildOptions();
    buildStats();
    bindControls();
    readUrl();
    update();
  }

  start();
})();
