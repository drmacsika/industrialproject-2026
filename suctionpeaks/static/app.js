/* Suction signal viewer: one page with a recording picker and three cards. Plain JavaScript, no build step.
   Plotly is loaded from /static/vendor/. Only plain SVG traces ("scatter") are used, so the page also works on
   machines without WebGL. The address (#<id>/<card>) remembers the open recording and the card. */
(function () {
  "use strict";

  var OVERVIEW_POINTS = 4000, DETAIL_POINTS = 6000, MARKERS = 3000;   // the server keeps to these; checked again here
  var MIN_LEN = 0.05, MAX_LEN = 120;
  var COLORS = { 1: "#2c6fbb", 2: "#e07b00" };
  var CARDS = ["peaks", "volume", "size"];
  var GROUPS = ["Recordings", "New files found"];
  var LONG = 48;                                   // a longer id or file name is shortened in the list
  var MORE = "See more information about this", LESS = "Hide the details";
  var S = {
    mode: "manifest", recs: [], unlisted: [], samples: [], materials: [], concs: [], units: [],
    options: [], filtered: [], active: -1, picked: null, target: null, openNo: 0,
    card: "peaks", more: { peaks: false, volume: false, size: false },
    rendered: { peaks: null, volume: null, size: null }, req: { peaks: 0, volume: 0, size: 0 }, tries: {},
    ov: null, win: { start: 0, length: 5 }, reqNo: 0, timer: null, ovBound: false, detBound: false, quiet: false
  };

  // ------------------------------------------------------------------ small tools
  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function show(el, on) { if (el) { el.hidden = !on; } }
  function text(el, t) { el.textContent = t || ""; show(el, !!t); }
  function num(x, d) { return (x == null || isNaN(x)) ? "" : Number(x).toFixed(d); }
  function section(card) { return $("card-" + card); }
  function q(card, sel) { return section(card).querySelector(sel); }
  function sectionError(card, msg) { text(q(card, ".main .error"), msg); }
  function topError(msg) { text($("top-error"), msg); }

  function api(method, url, body) {
    var opts = { method: method, headers: {} };
    if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
    return fetch(url, opts).then(function (r) {
      return r.text().then(function (t) {
        var data = null;
        try { data = t ? JSON.parse(t) : {}; } catch (e) { data = null; }
        if (!r.ok) {
          var err = new Error(data && data.error ? data.error : "The server answered with an error (" + r.status + ").");
          err.status = r.status;
          throw err;
        }
        if (data === null) { throw new Error("The server sent an answer that is not readable."); }
        return data;
      });
    }, function () {
      throw new Error("The viewer cannot reach its server. Is it still running in the terminal?");
    });
  }

  // ------------------------------------------------------------------ jobs
  function watchJob(job, onUpdate, onDone) {
    var since = 0, fails = 0;
    function poll() {
      api("GET", "/api/jobs/" + encodeURIComponent(job.id) + "?since=" + since).then(function (d) {
        var j = d.job; fails = 0;
        since = j.next || since;
        if (onUpdate) { onUpdate(j); }
        if (j.state === "running") { setTimeout(poll, 600); } else if (onDone) { onDone(j); }
      }).catch(function (e) {
        if (++fails > 20) { if (onDone) { onDone({ state: "failed", message: e.message }); } return; }
        setTimeout(poll, 2000);
      });
    }
    if (onUpdate) { onUpdate(Object.assign({}, job, { log: [] })); }   // the log comes with the first poll
    setTimeout(poll, 300);
  }
  function drawProgress(el, j, prefix) {
    show(el, true);
    el.querySelector("progress").value = j.progress || 0;
    el.querySelector(".stage").textContent = (prefix || "") + (j.stage || "") + " (" + Math.round((j.progress || 0) * 100) + "%)";
    var note = el.querySelector(".note");
    if (note) { note.textContent = j.note || ""; }
  }
  function waitForJob(el, message, then) {          // another job runs: say so, wait until it ends, then go on
    show(el, true);
    el.querySelector("progress").removeAttribute("value");
    el.querySelector(".stage").textContent = message;
    var note = el.querySelector(".note");
    if (note) { note.textContent = "This starts by itself when it is finished."; }
    (function poll() {
      api("GET", "/api/jobs/current").then(function (d) {
        if (d.job && d.job.state === "running") { setTimeout(poll, 1000); return; }
        show(el, false); then();
      }).catch(function () { setTimeout(poll, 2000); });
    })();
  }

  // ------------------------------------------------------------------ the list of recordings
  function loadList() {
    return api("GET", "/api/recordings").then(function (d) {
      S.mode = d.mode; S.recs = d.recordings; S.unlisted = d.unlisted || []; S.samples = d.samples || [];
      S.materials = d.materials || []; S.concs = d.concentrations || []; S.units = d.units || [];
      S.options = S.recs.map(function (r) {
        return { key: "id:" + r.id, kind: "id", id: r.id, label: r.id, tag: r.tag, group: GROUPS[0],
          note: r.conversion_note, size: r.size };
      }).concat(S.unlisted.map(function (u) {
        return { key: "new:" + u.token, kind: "new", token: u.token, label: u.name, tag: u.tag || "not described",
          group: GROUPS[1], note: u.conversion_note, size: u.size };
      }));
      [S.target, S.picked].forEach(function (old) {   // keep the same objects, so answers on their way still match
        if (!old) { return; }
        for (var i = 0; i < S.options.length; i++) {
          if (S.options[i].key === old.key) { Object.assign(old, S.options[i]); S.options[i] = old; return; }
        }
      });
      return d;
    }).catch(function (e) { topError(e.message); });
  }
  function byKey(key) {
    for (var i = 0; i < S.options.length; i++) { if (S.options[i].key === key) { return S.options[i]; } }
    return null;
  }
  function byLabel(label) {
    var low = String(label || "").trim().toLowerCase();
    for (var i = 0; i < S.options.length; i++) { if (S.options[i].label.toLowerCase() === low) { return S.options[i]; } }
    return null;
  }

  // ------------------------------------------------------------------ the picker (combobox and listbox)
  var input = $("pick-input"), list = $("pick-list");
  function shortLabel(s) { return s.length <= LONG ? s : s.slice(0, LONG - 18) + "…" + s.slice(-15); }
  function matches(query) {
    var w = String(query || "").trim().toLowerCase();
    return S.options.filter(function (o) { return !w || (o.label + " " + o.tag).toLowerCase().indexOf(w) >= 0; });
  }
  function isOpen() { return !list.hidden; }
  function openList(all) {
    var value = input.value;
    S.filtered = (all || (S.picked && value === S.picked.label)) ? S.options.slice() : matches(value);
    S.active = S.picked ? S.filtered.indexOf(S.picked) : -1;
    if (S.active < 0 && S.filtered.length) { S.active = 0; }
    drawList();
    show(list, true);
    input.setAttribute("aria-expanded", "true");
  }
  function closeList() {
    show(list, false);
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }
  function drawList() {
    list.innerHTML = "";
    if (!S.filtered.length) {
      list.innerHTML = "<div class='pick-empty' role='presentation'>" +
        (S.options.length ? "No recording matches." : "No recordings found.") + "</div>";
      input.removeAttribute("aria-activedescendant");
      return;
    }
    GROUPS.forEach(function (gname, gi) {
      var items = S.filtered.filter(function (o) { return o.group === gname; });
      if (!items.length) { return; }
      var grp = document.createElement("div");
      grp.setAttribute("role", "group"); grp.setAttribute("aria-labelledby", "pick-g" + gi);
      var head = document.createElement("div");
      head.className = "group-head"; head.id = "pick-g" + gi; head.setAttribute("role", "presentation");
      head.textContent = gname;
      grp.appendChild(head);
      items.forEach(function (o) {
        var i = S.filtered.indexOf(o), el = document.createElement("div");
        el.className = "option" + (i === S.active ? " active" : "");
        el.id = "pick-o" + i;
        el.setAttribute("role", "option");
        el.setAttribute("aria-selected", i === S.active ? "true" : "false");
        el.title = o.label + " (" + o.tag + ")";
        el.innerHTML = "<span class='opt-label'>" + esc(shortLabel(o.label)) + "</span><span class='opt-tag'>" + esc(o.tag) + "</span>";
        el.addEventListener("mousedown", function (ev) {
          ev.preventDefault();
          choose(o); closeList(); $("open-btn").focus();
        });
        grp.appendChild(el);
      });
      list.appendChild(grp);
    });
    if (S.active >= 0) {
      input.setAttribute("aria-activedescendant", "pick-o" + S.active);
      var el = $("pick-o" + S.active);
      if (el && el.scrollIntoView) { el.scrollIntoView({ block: "nearest" }); }
    }
  }
  function moveActive(step) {
    if (!S.filtered.length) { return; }
    S.active = (S.active + step + S.filtered.length) % S.filtered.length;
    drawList();
    firstNote(S.filtered[S.active]);
  }
  function choose(o) {
    S.picked = o;
    input.value = o.label;
    input.title = o.label;
    firstNote(o);
  }
  function firstNote(o) { text($("first-note"), o && o.note ? o.note : ""); }

  input.addEventListener("input", function () {
    S.picked = null; input.title = "";
    openList(false);
    firstNote(S.filtered[S.active]);
  });
  input.addEventListener("click", function () { if (!isOpen()) { openList(true); } });
  input.addEventListener("blur", function () { setTimeout(closeList, 120); });
  input.addEventListener("keydown", function (ev) {
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      if (!isOpen()) { openList(true); return; }
      moveActive(ev.key === "ArrowDown" ? 1 : -1);
    } else if (ev.key === "Enter") {
      ev.preventDefault();
      if (isOpen() && S.active >= 0 && S.filtered[S.active]) { choose(S.filtered[S.active]); }
      closeList();
      openPicked();
    } else if (ev.key === "Escape") {
      if (isOpen()) { ev.preventDefault(); closeList(); return; }
      if (S.target) { choose(S.target); }
    } else if (ev.key === "Tab") {
      if (isOpen() && S.active >= 0 && S.filtered[S.active]) { choose(S.filtered[S.active]); }
      closeList();                                    // the focus goes on to Open
    }
  });
  $("pick-arrow").addEventListener("mousedown", function (ev) {
    ev.preventDefault();
    if (isOpen()) { closeList(); } else { input.focus(); openList(true); }
  });
  $("open-btn").addEventListener("click", function () { openPicked(); });

  function openPicked() {
    var o = S.picked || byLabel(input.value);
    if (!o) {
      var m = matches(input.value);
      if (m.length === 1) { o = m[0]; }
    }
    if (!o) { topError("Pick a recording from the list: type part of its name and choose it."); return; }
    choose(o);
    openOption(o);
  }

  // ------------------------------------------------------------------ open a recording
  function base(o) {
    return o.kind === "id" ? "/api/recordings/" + encodeURIComponent(o.id) : "/api/new/" + encodeURIComponent(o.token);
  }
  function openOption(o) {
    topError(""); show($("pick-first"), false);
    var my = ++S.openNo, bar = $("open-progress");
    api("POST", base(o) + "/open").then(function (d) {
      if (my !== S.openNo) { return; }
      if (d.ready) { opened(o, d.result); return; }
      watchJob(d.job, function (j) { if (my === S.openNo && j.state === "running") { drawProgress(bar, j); } },
        function (j) {
          if (my !== S.openNo) { return; }
          show(bar, false);
          if (j.state === "done") { opened(o, j.result); } else { topError(j.message || "The recording could not be opened."); }
        });
    }).catch(function (e) {
      if (my !== S.openNo) { return; }
      if (e.status === 409) { waitForJob(bar, e.message, function () { if (my === S.openNo) { openOption(o); } }); return; }
      topError(e.message);
    });
  }
  function opened(o, result) {
    var changed = !S.target || S.target.key !== o.key;
    S.target = o; S.picked = o;
    input.value = o.label; input.title = o.label;
    firstNote(null);
    document.body.className = "open";
    show($("content"), true);
    text($("open-line"), result && result.short ? result.short : "Opened");
    $("open-sentence").textContent = result && result.sentence ? result.sentence : "";
    S.rendered = { peaks: null, volume: null, size: null };
    if (changed) { S.tries = {}; }
    showCard(S.card);
    loadList();                                       // the status of the files may have changed
  }

  // ------------------------------------------------------------------ the address: #<id>/<card> or #new:<token>/<card>
  function hashFor() {
    if (!S.target) { return ""; }
    var part = S.target.kind === "id" ? encodeURIComponent(S.target.id).replace(/:/g, "%3A") : "new:" + S.target.token;
    return "#" + part + "/" + S.card;
  }
  function writeHash() {
    var h = hashFor();
    if (h && location.hash !== h) { history.replaceState(null, "", h); }
  }
  function readHash() {
    var h = (location.hash || "").slice(1), i = h.lastIndexOf("/");
    if (!h || i < 0) { return null; }
    var part = h.slice(0, i), card = h.slice(i + 1), key;
    try {
      key = part.indexOf("new:") === 0 ? part : "id:" + decodeURIComponent(part);
    } catch (e) { return null; }
    return { key: key, card: CARDS.indexOf(card) >= 0 ? card : "peaks" };
  }
  function applyHash() {
    var h = readHash();
    if (!h) { return; }
    var o = byKey(h.key);
    S.card = h.card;
    if (!o) { topError("The recording named in the address is not in the list any more. Pick another one."); return; }
    if (S.target && S.target.key === o.key) { showCard(h.card); return; }
    choose(o);
    openOption(o);
  }
  window.addEventListener("hashchange", applyHash);

  // ------------------------------------------------------------------ cards and the "more" toggles
  Array.prototype.forEach.call(document.querySelectorAll("#cards .card"), function (b) {
    b.addEventListener("click", function () {
      var card = b.getAttribute("data-card");
      if (!S.target) { show($("pick-first"), true); S.card = card; return; }
      showCard(card);
    });
  });
  CARDS.forEach(function (card) {
    q(card, ".more-toggle").addEventListener("click", function () {
      S.more[card] = !S.more[card];
      drawToggle(card);
      if (card === "peaks" && S.more.peaks) { resizePlots(); }
      var f = card === "volume" && S.more.volume ? q("volume", ".report-box iframe") : null;
      if (f) { fitFrame(f); }
    });
  });
  function drawToggle(card) {
    var b = q(card, ".more-toggle"), box = q(card, ".more");
    b.setAttribute("aria-expanded", S.more[card] ? "true" : "false");
    b.textContent = S.more[card] ? LESS : MORE;
    show(box, S.more[card] && !b.hidden);
  }
  function showCard(card) {
    S.card = card;
    Array.prototype.forEach.call(document.querySelectorAll("#cards .card"), function (b) {
      b.setAttribute("aria-pressed", b.getAttribute("data-card") === card ? "true" : "false");
    });
    CARDS.forEach(function (c) { show(section(c), c === card); drawToggle(c); });
    show($("pick-first"), false);
    if (!S.target) { return; }
    writeHash();
    if (S.rendered[card] !== S.target.key) {
      S.rendered[card] = S.target.key;
      if (card === "peaks") { renderPeaks(); } else { renderAnswer(card); }
    } else if (card === "peaks") {
      resizePlots();
    }
  }

  // ------------------------------------------------------------------ 2 see the peaks
  function renderPeaks() {
    var t = S.target, my = ++S.req.peaks;
    sectionError("peaks", "");
    $("peaks-headline").textContent = "Loading…";
    api("GET", base(t) + "/overview").then(function (d) {
      if (my !== S.req.peaks || t !== S.target) { return; }
      S.ov = d;
      $("peaks-headline").textContent = d.headline;
      var c = d.counts;
      $("rec-counts").textContent = c && c.peaks_valid != null ? "Whole recording: " + c.peaks_valid + " valid detections in " +
        c.clusters_valid + " peak clusters, " + d.passes_in_manifest + " pass" + (d.passes_in_manifest === 1 ? "" : "es") +
        (t.kind === "new" ? " (not in the list of recordings yet, so nothing is saved)." : ".") : (d.counts_note || "");
      $("open-sentence").textContent = d.open_sentence || "";
      var passes = d.passes.map(function (p) { return "pass " + p.number + ": " + num(p.start_s, 1) + " to " + num(p.end_s, 1) + " s"; });
      $("pass-line").textContent = (d.passes.length ? d.passes.length + " pass" + (d.passes.length === 1 ? "" : "es") +
        " (the number comes from the list of recordings; split at the longest pauses): " + passes.join("; ") + "." :
        "No valid peaks, so no passes.") + (d.pass_note ? " Note: " + d.pass_note + "." : "");
      var len = currentLength();
      S.win = clampWin(d.first_peak_s == null ? 0 : d.first_peak_s - 0.2 * len, len);
      drawOverview(); loadWindow(0);
    }).catch(function (e) {
      if (my !== S.req.peaks) { return; }
      $("peaks-headline").textContent = "";
      sectionError("peaks", e.message);
    });
  }
  function currentLength() { return parseFloat($("win-length").value) || 5; }
  function duration() { return S.ov ? S.ov.duration_s : 0; }
  function clampWin(start, length) {
    length = Math.min(Math.max(length, MIN_LEN), MAX_LEN, Math.max(duration(), MIN_LEN));
    start = Math.min(Math.max(0, start), Math.max(0, duration() - length));
    return { start: start, length: length };
  }
  function near(a, b) { return Math.abs(a - b) <= 1e-6 * Math.max(1, duration()); }
  function moveTo(start, length, delay) {
    S.win = clampWin(start, length == null ? S.win.length : length);
    drawBox(); loadWindow(delay == null ? 0 : delay);
  }
  function boxShape() {
    return { type: "rect", xref: "x", yref: "paper", x0: S.win.start, x1: S.win.start + S.win.length, y0: 0, y1: 1,
      line: { color: "#2c6fbb", width: 2 }, fillcolor: "rgba(44,111,187,0.15)" };
  }
  function bandTrace(items, color, label) {
    var x = [], y = [];
    items.forEach(function (p) {
      x.push(p.start_s, p.start_s, p.end_s, p.end_s, p.start_s, null);
      y.push(0, 1, 1, 0, 0, null);
    });
    return { type: "scatter", mode: "lines", x: x, y: y, fill: "toself", fillcolor: color, line: { width: 0 },
      yaxis: "y2", hoverinfo: "skip", name: label };
  }
  function overviewTraces() {
    var ch = parseInt($("channel").value, 10), env = S.ov.envelope;
    var t = env.t.slice(0, OVERVIEW_POINTS / 2);
    var mx = env["max" + ch].slice(0, t.length), mn = env["min" + ch].slice(0, t.length);
    var plateaus = S.ov.plateaus.filter(function (p) { return p.channel === ch; });
    return [
      bandTrace(S.ov.passes, "rgba(47,111,94,0.13)", "passes"),
      bandTrace(plateaus, "rgba(220,0,0,0.30)", "plateaus"),
      { type: "scatter", mode: "lines", x: t, y: mx, line: { width: 0.7, color: COLORS[ch] }, hoverinfo: "none", name: "max" },
      { type: "scatter", mode: "lines", x: t, y: mn, line: { width: 0.7, color: COLORS[ch] }, fill: "tonexty",
        fillcolor: COLORS[ch] + "55", hoverinfo: "none", name: "min" }
    ];
  }
  function overviewLayout() {
    var ann = S.ov.passes.map(function (p) {
      return { x: (p.start_s + p.end_s) / 2, y: 1, xref: "x", yref: "paper", yanchor: "bottom", text: "pass " + p.number,
        showarrow: false, font: { size: 11, color: "#2f6f5e" } };
    });
    return { margin: { l: 55, r: 15, t: 18, b: 32 }, showlegend: false, hovermode: "x", dragmode: "zoom",
      xaxis: { range: [0, duration()], title: { text: "time (s)", standoff: 4 } },
      yaxis: { fixedrange: true, title: { text: "adc" + $("channel").value } },
      yaxis2: { overlaying: "y", range: [0, 1], visible: false, fixedrange: true },
      shapes: [boxShape()], annotations: ann };
  }
  function drawOverview() {
    if (!S.ov) { return; }
    S.quiet = true;
    Plotly.react("overview", overviewTraces(), overviewLayout(),
      { displayModeBar: false, doubleClick: false, responsive: true, edits: { shapePosition: true } }
    ).then(function () { S.quiet = false; });
    if (!S.ovBound) {
      var ov = $("overview");
      ov.on("plotly_click", function (ev) {
        if (!ev || !ev.points || !ev.points.length) { return; }
        moveTo(ev.points[0].x - S.win.length / 2);
      });
      ov.on("plotly_relayout", function (ev) {
        if (S.quiet || !ev) { return; }
        if (ev["xaxis.range[0]"] !== undefined) {           // a drag across the overview: zoom to that part
          var a = ev["xaxis.range[0]"], b = ev["xaxis.range[1]"];
          if (near(a, 0) && near(b, duration())) { return; }
          var len = Math.min(Math.max(b - a, MIN_LEN), MAX_LEN);
          setLengthSelect(len);
          moveTo(b - a > MAX_LEN ? (a + b) / 2 - len / 2 : a, len);
          drawOverview();                                    // the overview itself always shows the whole recording
        } else if (ev["shapes[0].x0"] !== undefined) {       // the window box was dragged
          if (near(ev["shapes[0].x0"], S.win.start)) { return; }
          moveTo(ev["shapes[0].x0"]);
        }
      });
      S.ovBound = true;
    }
  }
  function drawBox() {
    if (!S.ov) { return; }
    S.quiet = true;
    Plotly.relayout("overview", { "shapes[0].x0": S.win.start, "shapes[0].x1": S.win.start + S.win.length })
      .then(function () { S.quiet = false; }, function () { S.quiet = false; });
  }
  function setLengthSelect(len) {
    var sel = $("win-length"), best = sel.options[0].value;
    Array.prototype.forEach.call(sel.options, function (o) {
      if (Math.abs(parseFloat(o.value) - len) < Math.abs(parseFloat(best) - len)) { best = o.value; }
    });
    sel.value = best;
  }
  function loadWindow(delay) {
    clearTimeout(S.timer);
    S.timer = setTimeout(fetchWindow, delay || 0);
  }
  function fetchWindow() {
    var t = S.target;
    if (!t || !S.ov) { return; }
    var thr = parseFloat($("threshold").value);
    if (!(thr > 0)) { sectionError("peaks", "The threshold must be a number above 0 (the usual value is 85)."); return; }
    var my = ++S.reqNo;
    var qs = "start=" + S.win.start + "&length=" + S.win.length + "&threshold=" + thr + "&channel=" + $("channel").value;
    api("GET", base(t) + "/window?" + qs).then(function (d) {
      if (my !== S.reqNo || t !== S.target) { return; }    // an older answer: a newer request is on its way
      sectionError("peaks", "");
      S.win = { start: d.start_s, length: d.length_s };
      drawDetail(d); drawBox(); drawWindowText(d);
    }).catch(function (e) { if (my === S.reqNo) { sectionError("peaks", e.message); } });
  }
  function markerTrace(m, name, marker, label) {
    var n = Math.min(m.t.length, MARKERS);
    return { type: "scatter", mode: "markers", x: m.t.slice(0, n), y: m.y.slice(0, n), name: name, marker: marker,
      text: m.t.slice(0, n).map(function (t, i) { return label + (m.cluster[i] >= 0 ? ", cluster " + m.cluster[i] : "") + "<br>" + t.toFixed(4) + " s"; }),
      hoverinfo: "text" };
  }
  function drawDetail(d) {
    var ch = d.channel;
    var n = Math.min(d.signal.t.length, DETAIL_POINTS);
    var traces = [
      { type: "scatter", mode: "lines", x: d.signal.t.slice(0, n), y: d.signal.y.slice(0, n), name: "adc" + ch,
        line: { width: 1, color: COLORS[ch] }, hoverinfo: "skip" },
      markerTrace(d.detections, "detections", { size: 5, color: "#1b2a4a", opacity: 0.7 }, "detection"),
      markerTrace(d.heads, "peak groups (one marker per group)", { size: 12, color: "#c0392b", symbol: "triangle-down",
        line: { width: 1, color: "#fff" } }, "peak"),
      markerTrace(d.in_plateau, "inside a plateau (not counted)", { size: 7, color: "#8a8f98", symbol: "x" }, "inside a plateau")
    ];
    var shapes = d.plateaus.filter(function (p) { return p.channel === ch; }).map(function (p) {
      return { type: "rect", xref: "x", yref: "paper", x0: p.start_s, x1: p.end_s, y0: 0, y1: 1,
        fillcolor: "rgba(220,0,0,0.12)", line: { width: 0 } };
    });
    var layout = { margin: { l: 60, r: 15, t: 30, b: 40 }, hovermode: "closest", dragmode: "pan", shapes: shapes,
      legend: { orientation: "h", y: 1.08, x: 0 },
      xaxis: { range: [d.start_s, d.end_s], title: { text: "time (s)", standoff: 4 } },
      yaxis: { autorange: true, title: { text: "adc" + ch + " (counts)" } } };
    S.quiet = true;
    Plotly.react("detail", traces, layout, { displayModeBar: false, scrollZoom: true, responsive: true, doubleClick: false })
      .then(function () { S.quiet = false; });
    if (!S.detBound) {
      $("detail").on("plotly_relayout", function (ev) {
        if (S.quiet || !ev || ev["xaxis.range[0]"] === undefined) { return; }
        var a = ev["xaxis.range[0]"], b = ev["xaxis.range[1]"];
        if (near(a, S.win.start) && near(b, S.win.start + S.win.length)) { return; }
        S.win = clampWin(a, b - a);
        setLengthSelect(S.win.length);
        drawBox(); loadWindow(300);                         // wait until the wheel or the drag stops
      });
      S.detBound = true;
    }
  }
  function drawWindowText(d) {
    $("win-sentence").textContent = d.sentence;
    text($("win-caps"), d.caps.join(" "));
    $("win-note").textContent = d.note;
    var tb = $("cluster-table").querySelector("tbody"); tb.innerHTML = "";
    if (!d.clusters.length) { tb.innerHTML = "<tr><td colspan='5'>No peak clusters in this window.</td></tr>"; return; }
    d.clusters.forEach(function (c) {
      var tr = document.createElement("tr");
      tr.innerHTML = "<td>" + c.cluster + "</td><td class='num'>" + num(c.time_s, 4) + "</td><td class='num'>" + num(c.height, 1) +
        "</td><td class='num'>" + num(c.width_ms, 2) + "</td><td class='num'>" + num(c.delay_ms, 2) + "</td>";
      tr.onclick = function () { moveTo(c.time_s - S.win.length / 2); };
      tb.appendChild(tr);
    });
  }
  $("btn-first").onclick = function () {
    if (S.ov && S.ov.first_peak_s != null) { moveTo(S.ov.first_peak_s - 0.2 * S.win.length); }
  };
  $("btn-back").onclick = function () { moveTo(S.win.start - S.win.length); };
  $("btn-next").onclick = function () { moveTo(S.win.start + S.win.length); };
  $("btn-pass").onclick = function () {
    if (!S.ov || !S.ov.passes.length) { return; }
    var centre = S.win.start + S.win.length / 2, next = null;
    S.ov.passes.forEach(function (p) { if (next === null && p.start_s > centre + 1e-6) { next = p; } });
    next = next || S.ov.passes[0];
    moveTo(next.start_s - 0.2 * S.win.length);
  };
  $("win-length").onchange = function () {
    var len = currentLength(), centre = S.win.start + S.win.length / 2;
    moveTo(centre - len / 2, len);
  };
  $("channel").onchange = function () { drawOverview(); loadWindow(0); };
  $("btn-detect").onclick = function () { loadWindow(0); };
  $("threshold").addEventListener("keydown", function (ev) { if (ev.key === "Enter") { loadWindow(0); } });
  document.addEventListener("keydown", function (ev) {
    if (S.card !== "peaks" || !S.ov || !S.target) { return; }
    var tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") { return; }
    if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
      ev.preventDefault();
      S.win = clampWin(S.win.start + (ev.key === "ArrowLeft" ? -0.5 : 0.5) * S.win.length, S.win.length);
      drawBox(); loadWindow(250);
    }
  });
  function resizePlots() {
    ["overview", "detail"].forEach(function (id) { if ($(id).data) { Plotly.Plots.resize(id); } });
  }

  // ------------------------------------------------------------------ 3 and 4: the answer cards
  function resetAnswer(card) {
    var sec = section(card);
    Array.prototype.forEach.call(sec.querySelectorAll(".main .answer, .main .sub, .main .reason, .main .unconfirmed, .main .guard, .main .form-box, .main .error"),
      function (el) { el.textContent = ""; show(el, false); });
    var h = sec.querySelector(".main .answer");
    h.classList.remove("unreliable");
    show(h, true);
    show(q(card, ".more-toggle"), false);
    drawToggle(card);
  }
  function busy(card, on) { show(q(card, ".main .busy"), on); }
  function reason(card, msg, again) {
    busy(card, false);
    var el = q(card, ".main .reason");
    el.textContent = msg; show(el, true);
    if (again) {
      var b = document.createElement("button");
      b.type = "button"; b.className = "secondary"; b.textContent = "Try again"; b.style.marginLeft = "10px";
      b.onclick = function () { S.tries = {}; renderAnswer(card); };
      el.appendChild(b);
    }
  }
  function renderAnswer(card) {
    var t = S.target, my = ++S.req[card];
    resetAnswer(card);
    if (t.kind === "new") { showForm(card, t); return; }
    var bar = q(card, ".main .busy");
    show(bar, true);
    bar.querySelector("progress").removeAttribute("value");
    bar.querySelector(".stage").textContent = "Working it out…";
    bar.querySelector(".note").textContent = "";
    var req = card === "volume" ? api("GET", base(t) + "/volume") : api("POST", base(t) + "/predict");
    req.then(function (d) {
      if (my !== S.req[card] || t !== S.target) { return; }
      if (d.state === "prepare") { prepare(card, t, d.why, my); return; }
      busy(card, false);
      if (d.state === "none") { reason(card, d.reason); return; }
      S.tries[card + "|" + t.key] = 0;
      if (card === "volume") { fillVolume(d); } else { fillSize(d); }
    }).catch(function (e) {
      if (my !== S.req[card]) { return; }
      busy(card, false); sectionError(card, e.message);
    });
  }
  function prepare(card, t, why, my) {           // make what the card needs, by itself, then draw the card again
    var key = card + "|" + t.key, bar = q(card, ".main .busy");
    S.tries[key] = (S.tries[key] || 0) + 1;
    if (S.tries[key] > 2) {
      reason(card, "The preparation finished, but the answer is still not ready. Look at the terminal where the viewer runs, or press \"Update all results\" in card 3.", true);
      return;
    }
    drawProgress(bar, { stage: why, progress: 0 });
    api("POST", base(t) + "/prepare?for=" + card).then(function (d) {
      if (my !== S.req[card]) { return; }
      if (d.ready) { renderAnswer(card); return; }
      watchJob(d.job, function (j) { if (my === S.req[card] && j.state === "running") { drawProgress(bar, j); } },
        function (j) {
          if (my !== S.req[card]) { return; }
          if (j.state === "done") {
            CARDS.forEach(function (c) { if (c !== card && c !== "peaks") { S.rendered[c] = null; } });
            renderAnswer(card);
          } else {
            reason(card, j.message || "The preparation stopped.", true);
          }
        });
    }).catch(function (e) {
      if (my !== S.req[card]) { return; }
      if (e.status === 409) {
        waitForJob(bar, e.message, function () { if (my === S.req[card]) { prepare(card, t, why, my); } });
        return;
      }
      busy(card, false); sectionError(card, e.message);
    });
  }
  function fillVolume(d) {
    var m = d.more;
    q("volume", ".main .answer").textContent = d.sentence;
    text(q("volume", ".main .per-pass"), d.per_pass);
    text(q("volume", ".main .known"), d.known_line);
    text(q("volume", ".main .setup-line"), d.setup_line);
    text(q("volume", ".more .loo-line"), d.loo_line);
    q("volume", ".group-sentence").textContent = m.group_sentence || "There is no sentence about this kind of recording yet.";
    var w = q("volume", ".more .warnings");
    w.innerHTML = (m.warnings || []).map(esc).join("<br>"); show(w, (m.warnings || []).length > 0);
    text(q("volume", ".split-note"), m.split_note ? "Note on the passes: " + m.split_note + "." : "");
    q("volume", ".checks").textContent = m.checks.length ? m.checks.join("\n") :
      (m.checks_note || "No check names this recording.");
    q("volume", ".update-text").textContent = m.update;
    show(q("volume", ".all-results"), !!m.index);
    var box = q("volume", ".report-box");
    if (m.report) {
      var f = box.querySelector("iframe");
      if (!f) {
        f = document.createElement("iframe");
        f.onload = function () { fitFrame(f); };
        box.innerHTML = ""; box.appendChild(f);
      }
      f.title = "Calibration report of " + m.group;
      if (f.getAttribute("data-src") !== m.report) { f.setAttribute("data-src", m.report); f.src = m.report + "?t=" + Date.now(); }
    } else {
      box.innerHTML = "<p class='hint'>The report of this group is missing. Press \"Update all results\".</p>";
    }
    show(q("volume", ".more-toggle"), true); drawToggle("volume");
  }
  function fitFrame(f) {                          // the report's own height; a hidden frame keeps the default
    try {
      var h = f.contentDocument.documentElement.scrollHeight;
      if (h > 200) { f.style.height = (h + 30) + "px"; }
    } catch (e) { /* keep the default height */ }
  }
  function fillSize(d) {
    var h = q("size", ".main .answer");
    h.textContent = d.headline;
    h.classList.toggle("unreliable", !!d.not_reliable);
    text(q("size", ".main .setup-line"), d.setup_line);
    text(q("size", ".main .unconfirmed"), d.unconfirmed_line);
    text(q("size", ".main .guard"), d.guard_sentence);
    text(q("size", ".known-line"), d.known_line);
    text(q("size", ".loo-line"), d.loo_line);
    var w = q("size", ".more .warnings");
    w.innerHTML = (d.warnings || []).map(esc).join("<br>"); show(w, (d.warnings || []).length > 0);
    q("size", ".block").textContent = d.block;
    var img = q("size", ".figure");
    if (d.figure) { img.src = d.figure; show(img, true); } else { show(img, false); }
    text(q("size", ".figure-problem"), d.figure_problem);
    q("size", ".text-file").href = d.text_file;
    show(q("size", ".more-toggle"), true); drawToggle("size");
  }

  // ------------------------------------------------------------------ the form for a file that is not in the list
  var FIELDS = [
    ["material", "What is it?", "for example tumour", "materials"],
    ["concentration", "Concentration (if known)", "for example high", "concs"],
    ["amount", "Amount (leave empty if unknown: it will be predicted)", "", null],
    ["unit", "Unit", "for example g or ml", "units"],
    ["passes", "How many suction passes", "", null]
  ];
  function showForm(card, t) {
    var box = q(card, ".main .form-box");
    box.innerHTML = "";
    var h = document.createElement("h2"); h.textContent = "Tell the program about this recording";
    var p = document.createElement("p"); p.className = "hint";
    p.textContent = "\"" + t.label + "\" is not in the list of recordings yet, so the program does not know what it is. " +
      "Fill in what you know and press Save; the rest can stay empty.";
    var form = document.createElement("form");
    FIELDS.forEach(function (f) {
      var lab = document.createElement("label"), inp = document.createElement("input");
      lab.appendChild(document.createTextNode(f[1]));
      inp.name = f[0]; inp.placeholder = f[2];
      if (f[0] === "passes") { inp.type = "number"; inp.min = "1"; inp.step = "1"; inp.value = "1"; }
      if (f[0] === "amount") { inp.inputMode = "decimal"; }
      if (f[0] === "material") { inp.required = true; }
      if (f[3] && S[f[3]].length) {
        var dl = document.createElement("datalist"); dl.id = "dl-" + card + "-" + f[0];
        S[f[3]].forEach(function (v) { var o = document.createElement("option"); o.value = v; dl.appendChild(o); });
        inp.setAttribute("list", dl.id); lab.appendChild(dl);
      }
      lab.appendChild(inp); form.appendChild(lab);
    });
    var sl = document.createElement("label"), sel = document.createElement("select");
    sl.appendChild(document.createTextNode("The same sample as another recording?"));
    sel.name = "sample";
    var none = document.createElement("option"); none.value = ""; none.textContent = "No, it is a sample of its own";
    sel.appendChild(none);
    S.samples.forEach(function (s) {
      var o = document.createElement("option"); o.value = s.sample;
      o.textContent = "Yes: " + s.sample + (s.ids.length === 1 && s.ids[0] === s.sample ? "" : " (" + s.ids.join(", ") + ")");
      sel.appendChild(o);
    });
    sl.appendChild(sel); form.appendChild(sl);
    var actions = document.createElement("div"); actions.className = "actions";
    var save = document.createElement("button"); save.type = "submit"; save.textContent = "Save";
    var msg = document.createElement("span"); msg.setAttribute("role", "status");
    actions.appendChild(save); actions.appendChild(msg); form.appendChild(actions);
    form.onsubmit = function (ev) {
      ev.preventDefault();
      var body = { token: t.token };
      ["material", "concentration", "amount", "unit", "passes", "sample"].forEach(function (k) { body[k] = form.elements[k].value; });
      save.disabled = true; msg.className = "hint"; msg.textContent = "Saving…";
      api("POST", "/api/manifest/add", body).then(function (d) {
        msg.className = "ok"; msg.textContent = d.sentence;
        loadList().then(function () {
          var o = byKey("id:" + d.id);
          if (o) { choose(o); openOption(o); }
        });
      }).catch(function (e) { save.disabled = false; msg.className = "error"; msg.textContent = e.message; });
    };
    box.appendChild(h); box.appendChild(p); box.appendChild(form);
    show(box, true);
  }

  // ------------------------------------------------------------------ Update all results (in card 3's details)
  q("volume", ".btn-update").addEventListener("click", function () {
    var bar = q("volume", ".run-progress"), log = q("volume", ".run-log"), line = q("volume", ".run-line");
    show(line, false); log.textContent = ""; show(log, true);
    this.disabled = true;
    var btn = this;
    api("POST", "/api/run").then(function (d) {
      watchJob(d.job, function (j) {
        if (j.state === "running") { drawProgress(bar, j); }
        if (j.log && j.log.length) { log.textContent += j.log.join("\n") + "\n"; log.scrollTop = log.scrollHeight; }
      }, function (j) {
        btn.disabled = false; show(bar, false);
        text(line, j.state === "done" ? j.result.sentence : (j.message || "The update stopped."));
        line.className = j.state === "done" ? "run-line ok" : "run-line error";
        S.rendered.volume = null; S.rendered.size = null;
        loadList().then(function () { if (S.target && S.card !== "peaks") { showCard(S.card); } });
      });
    }).catch(function (e) { btn.disabled = false; text(line, e.message); line.className = "run-line error"; });
  });

  // ------------------------------------------------------------------ start
  CARDS.forEach(drawToggle);
  loadList().then(function () {
    applyHash();
    return api("GET", "/api/info");
  }).then(function (d) {
    if (d && d.job && d.job.state === "running" && !S.openNo) {
      var bar = $("open-progress");
      watchJob(d.job, function (j) { if (j.state === "running") { drawProgress(bar, j, "Another job is running: " + j.title + ". "); } },
        function () { show(bar, false); });
    }
  }).catch(function () { /* the list shows the problem */ });
})();
