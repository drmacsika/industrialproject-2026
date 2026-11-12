/* Suction signal viewer: the four steps. Plain JavaScript, no build step. Plotly is loaded from /static/vendor/.
   Only plain SVG traces ("scatter") are used, so the page also works on machines without WebGL. */
(function () {
  "use strict";

  var OVERVIEW_POINTS = 4000, DETAIL_POINTS = 6000, MARKERS = 3000;   // the server keeps to these; checked again here
  var MIN_LEN = 0.05, MAX_LEN = 120;
  var COLORS = { 1: "#2c6fbb", 2: "#e07b00" };
  var S = {
    recs: [], mode: "manifest", current: null, ov: null, win: { start: 0, length: 5 }, reqNo: 0, timer: null,
    job: null, jobSince: 0, jobDone: null, ovBound: false, detBound: false, quiet: false, lastWindow: null,
    wanted: null
  };

  function $(id) { return document.getElementById(id); }
  function esc(s) {
    return String(s == null ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function show(el, on) { el.hidden = !on; }
  function activeTab() { var a = document.querySelector("#steps a.active"); return a ? a.getAttribute("data-tab") : "1"; }
  function section(n) { return $("tab" + n); }
  function showError(n, msg) {
    var box = section(n).querySelector(".error");
    box.textContent = msg; show(box, !!msg);
  }
  function clearError(n) { showError(n, ""); }
  function num(x, d) { return (x == null || isNaN(x)) ? "" : Number(x).toFixed(d); }

  function api(method, url, body) {
    var opts = { method: method, headers: {} };
    if (body !== undefined) { opts.headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(body); }
    return fetch(url, opts).then(function (r) {
      return r.text().then(function (text) {
        var data = null;
        try { data = text ? JSON.parse(text) : {}; } catch (e) { data = null; }
        if (!r.ok) {
          throw new Error(data && data.error ? data.error : "The server answered with an error (" + r.status + ").");
        }
        if (data === null) { throw new Error("The server sent an answer that is not readable."); }
        return data;
      });
    }, function () {
      throw new Error("The viewer cannot reach its server. Is it still running in the terminal?");
    });
  }

  // ------------------------------------------------------------------ tabs
  function showTab(n) {
    n = String(n);
    Array.prototype.forEach.call(document.querySelectorAll("section.tab"), function (s) {
      show(s, s.getAttribute("data-tab") === n);
    });
    Array.prototype.forEach.call(document.querySelectorAll("#steps a"), function (a) {
      a.classList.toggle("active", a.getAttribute("data-tab") === n);
    });
    if (n === "2") { fillRecSelect(); resizePlots(); }
    if (n === "3") { loadCalibration(); }
    if (n === "4") { loadSamples(); }
  }
  function tabFromHash() {                                // #tab2:<id> shows that recording, #tab4:<sample> predicts it
    var m = /^#tab([1-4])(?::(.+))?$/.exec(location.hash || "");
    if (!m) { return "1"; }
    S.wanted = m[2] ? { tab: m[1], name: decodeURIComponent(m[2]) } : null;
    return m[1];
  }
  window.addEventListener("hashchange", function () { showTab(tabFromHash()); });
  function goTab(n) { S.wanted = null; if (location.hash !== "#tab" + n) { location.hash = "#tab" + n; } else { showTab(n); } }

  // ------------------------------------------------------------------ jobs
  function watchJob(job, onDone) {
    S.job = job; S.jobSince = 0; S.jobDone = onDone || null;
    $("job-log").textContent = "";
    if (job.kind === "run") { $("run-log").textContent = ""; show($("run-log"), true); }
    drawJob(job);
    setTimeout(pollJob, 400);
  }
  function drawJob(job) {
    show($("jobbar"), true);
    $("job-title").textContent = job.title + ":";
    $("job-progress").value = job.progress || 0;
    $("job-stage").textContent = job.state === "running" ? job.stage + " (" + Math.round((job.progress || 0) * 100) + "%)"
      : (job.state === "done" ? "finished in " + job.seconds + " s" : "stopped");
    $("job-note").textContent = job.state === "running" ? (job.note || "") : "";
    if (job.log && job.log.length) {
      var text = job.log.join("\n") + "\n";
      $("job-log").textContent += text;
      $("job-log").scrollTop = $("job-log").scrollHeight;
      if (job.kind === "run") { $("run-log").textContent += text; $("run-log").scrollTop = $("run-log").scrollHeight; }
    }
    S.jobSince = job.next || S.jobSince;
  }
  function pollJob() {
    var job = S.job;
    if (!job) { return; }
    api("GET", "/api/jobs/" + encodeURIComponent(job.id) + "?since=" + S.jobSince).then(function (d) {
      var j = d.job;
      drawJob(j);
      if (j.state === "running") { setTimeout(pollJob, 700); return; }
      S.job = null;
      setTimeout(function () { if (!S.job) { show($("jobbar"), false); } }, 4000);
      var done = S.jobDone; S.jobDone = null;
      if (j.state === "failed") { showError(activeTab(), j.message || "The job stopped."); }
      if (done) { done(j); }
    }).catch(function (e) { showError(activeTab(), e.message); setTimeout(pollJob, 2000); });
  }
  $("job-log-toggle").onclick = function () {
    var log = $("job-log"); show(log, log.hidden);
    this.textContent = log.hidden ? "show log" : "hide log";
  };

  // ------------------------------------------------------------------ 1 open a recording
  function loadRecordings() {
    return api("GET", "/api/recordings").then(function (d) {
      S.recs = d.recordings; S.mode = d.mode;
      clearError("1");
      drawRecTable(); drawUnlisted(d.unlisted); fillRecSelect();
    }).catch(function (e) { showError("1", e.message); });
  }
  function statusClass(s) { return "status-" + s.replace(/ /g, "-"); }
  function drawRecTable() {
    var tb = $("rec-table").querySelector("tbody"); tb.innerHTML = "";
    if (!S.recs.length) {
      tb.innerHTML = "<tr><td colspan='7'>No recordings found." + (S.mode === "folder" ? " The folder has no files that look like recordings." : " The manifest has no rows.") + "</td></tr>";
      return;
    }
    S.recs.forEach(function (r) {
      var tr = document.createElement("tr");
      var results = S.mode === "folder" ? "" : (r.results_up_to_date ? "up to date" : "not yet");
      tr.innerHTML = "<td>" + esc(r.id) + "</td><td>" + esc(r.group || r.material) + "</td><td>" + esc(r.amount) +
        "</td><td class='num'>" + esc(r.size) + "</td><td><span class='" + statusClass(r.status) + "' title='" +
        esc(r.status_detail || r.conversion_note) + "'>" + esc(r.status) + "</span>" +
        (r.conversion_note ? "<div class='note'>" + esc(r.conversion_note) + "</div>" : "") + "</td><td>" + esc(results) +
        "</td><td></td>";
      var b = document.createElement("button");
      b.type = "button"; b.textContent = r.opened ? "See the peaks" : "Open";
      b.onclick = function () { openRec(r.id); };
      tr.lastChild.appendChild(b);
      tb.appendChild(tr);
    });
  }
  function openRec(id) {
    clearError("1");
    api("POST", "/api/recordings/" + encodeURIComponent(id) + "/open").then(function (d) {
      if (d.ready) { opened(d.id, d.result); return; }
      watchJob(d.job, function (j) { if (j.state === "done") { opened(d.id, j.result); } else { loadRecordings(); } });
    }).catch(function (e) { showError(activeTab(), e.message); });
  }
  function opened(id, result) {
    var line = result && result.sentence ? result.sentence : "";
    $("open-line").textContent = line; show($("open-line"), !!line);
    $("open-line2").textContent = line; show($("open-line2"), !!line);
    loadRecordings().then(function () {
      S.current = id; fillRecSelect(); goTab("2"); selectRec(id, true);
    });
  }

  var FIELDS = [["material", "Material", "for example tumour"], ["concentration", "Concentration", "for example high"],
    ["amount", "Amount", "blank = to predict"], ["unit", "Unit", "g or ml"], ["passes", "Passes", "1"],
    ["sample", "Sample", "blank = the id"], ["id", "Id", "blank = the file name"],
    ["source", "Source", ""], ["notes", "Notes", ""]];
  function drawUnlisted(list) {
    var box = $("unlisted"); box.innerHTML = "";
    var folder = S.mode === "folder";
    show($("unlisted-title"), !folder); show(box, !folder);
    if (folder) { return; }
    if (!list || !list.length) {
      box.innerHTML = "<p class='note'>None: every recording in the data folders is in the manifest.</p>"; return;
    }
    list.forEach(function (u) {
      var item = document.createElement("div"); item.className = "unlisted-item";
      item.innerHTML = "<div><span class='name'>" + esc(u.name) + "</span> <span class='note'>in " + esc(u.folder) +
        ", " + esc(u.size) + ": not in the manifest</span></div>";
      var form = document.createElement("form");
      FIELDS.forEach(function (f) {
        var lab = document.createElement("label"); lab.textContent = f[1];
        var inp = document.createElement("input"); inp.name = f[0]; inp.placeholder = f[2];
        if (f[0] === "source") { inp.value = "entered in the viewer (unconfirmed)"; inp.className = "wide"; }
        if (f[0] === "notes") { inp.className = "wide"; }
        lab.appendChild(inp); form.appendChild(lab);
      });
      var b = document.createElement("button"); b.type = "submit"; b.textContent = "Add to the manifest";
      form.appendChild(b);
      var msg = document.createElement("p"); msg.hidden = true;
      form.onsubmit = function (ev) {
        ev.preventDefault();
        var body = { token: u.token };
        FIELDS.forEach(function (f) { body[f[0]] = form.elements[f[0]].value; });
        api("POST", "/api/manifest/add", body).then(function (d) {
          msg.className = "ok"; msg.textContent = d.sentence; show(msg, true); loadRecordings();
        }).catch(function (e) { msg.className = "error"; msg.textContent = e.message; show(msg, true); });
      };
      item.appendChild(form); item.appendChild(msg); box.appendChild(item);
    });
  }

  // ------------------------------------------------------------------ 2 see the peaks
  function recById(id) {
    for (var i = 0; i < S.recs.length; i++) { if (S.recs[i].id === id) { return S.recs[i]; } }
    return null;
  }
  function fillRecSelect() {
    var sel = $("rec-select"), keep = S.current || sel.value;
    sel.innerHTML = "";
    S.recs.forEach(function (r) {
      var o = document.createElement("option"); o.value = r.id;
      o.textContent = r.id + (r.opened ? "" : " (not open yet)");
      sel.appendChild(o);
    });
    if (S.wanted && S.wanted.tab === "2" && recById(S.wanted.name)) {
      keep = S.wanted.name; S.wanted = null; sel.value = keep;
      if (activeTab() === "2") { selectRec(keep, true); }
      return;
    }
    if (keep && recById(keep)) { sel.value = keep; }
    if (!S.current && sel.value && activeTab() === "2") { selectRec(sel.value, false); }
  }
  $("rec-select").onchange = function () { selectRec(this.value, true); };
  $("rec-open").onclick = function () { if (S.current) { openRec(S.current); } };

  function countsText(r, counts, note) {
    if (counts && counts.peaks_valid != null) {
      return "Whole recording: " + counts.peaks_valid + " valid peaks, " + counts.clusters_valid + " peak clusters, " +
        r.passes + " pass" + (r.passes === 1 ? "" : "es") + ".";
    }
    return note || (S.mode === "folder" ? r.passes + " pass (no manifest)." : "No results for this recording yet: press Open in step 1.");
  }
  function selectRec(id, force) {
    var r = recById(id);
    if (!r) { return; }
    if (S.current === id && S.ov && !force) { return; }
    S.current = id; clearError("2");
    $("rec-counts").textContent = countsText(r, r.counts);
    show($("rec-open"), !r.opened);
    if (!r.opened) {
      S.ov = null;
      Plotly.purge("overview"); Plotly.purge("detail"); S.ovBound = false; S.detBound = false;
      $("win-sentence").textContent = "Press Open to see this recording" + (r.conversion_note ? " (" + r.conversion_note + ")" : "") + ".";
      $("pass-line").textContent = ""; $("win-note").textContent = ""; show($("win-caps"), false);
      $("cluster-table").querySelector("tbody").innerHTML = "";
      return;
    }
    api("GET", "/api/recordings/" + encodeURIComponent(id) + "/overview").then(function (d) {
      if (S.current !== id) { return; }
      S.ov = d;
      $("rec-counts").textContent = countsText(r, d.counts, d.counts_note);
      $("open-line2").textContent = d.open_sentence || ""; show($("open-line2"), !!d.open_sentence);
      var passes = d.passes.map(function (p) { return "pass " + p.number + ": " + num(p.start_s, 1) + " to " + num(p.end_s, 1) + " s"; });
      $("pass-line").textContent = (d.passes.length ? d.passes.length + " pass" + (d.passes.length === 1 ? "" : "es") +
        " (the number comes from the manifest; split at the longest pauses): " + passes.join("; ") + "." : "No valid peaks, so no passes.") +
        (d.pass_note ? " Note: " + d.pass_note + "." : "");
      var len = currentLength();
      var start = d.first_peak_s == null ? 0 : d.first_peak_s - 0.2 * len;
      S.win = clampWin(start, len);
      drawOverview(); loadWindow(0);
    }).catch(function (e) { showError("2", e.message); });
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
  function bandTrace(list, color, label) {
    var x = [], y = [];
    list.forEach(function (p) {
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
          if (near(a, 0) && near(b, duration())) { return; }  // the overview itself, drawn again by us
          var len = Math.min(Math.max(b - a, MIN_LEN), MAX_LEN);
          setLengthSelect(len);
          moveTo(b - a > MAX_LEN ? (a + b) / 2 - len / 2 : a, len);
          drawOverview();                                    // the overview itself always shows the whole recording
        } else if (ev["shapes[0].x0"] !== undefined) {       // the window box was dragged
          if (near(ev["shapes[0].x0"], S.win.start)) { return; }   // our own update of the box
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
    var id = S.current;
    if (!id || !S.ov) { return; }
    var thr = parseFloat($("threshold").value);
    if (!(thr > 0)) { showError("2", "The threshold must be a number above 0 (the usual value is 85)."); return; }
    var my = ++S.reqNo;
    var q = "start=" + S.win.start + "&length=" + S.win.length + "&threshold=" + thr + "&channel=" + $("channel").value;
    api("GET", "/api/recordings/" + encodeURIComponent(id) + "/window?" + q).then(function (d) {
      if (my !== S.reqNo || id !== S.current) { return; }    // an older answer: a newer request is on its way
      clearError("2");
      S.win = { start: d.start_s, length: d.length_s };
      S.lastWindow = d;
      drawDetail(d); drawBox(); drawWindowText(d);
    }).catch(function (e) { if (my === S.reqNo) { showError("2", e.message); } });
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
      markerTrace(d.heads, "peak cluster heads", { size: 12, color: "#c0392b", symbol: "triangle-down",
        line: { width: 1, color: "#fff" } }, "cluster head"),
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
        if (near(a, S.win.start) && near(b, S.win.start + S.win.length)) { return; }   // the window drawn by us
        S.win = clampWin(a, b - a);
        setLengthSelect(S.win.length);
        drawBox(); loadWindow(300);                         // wait until the wheel or the drag stops
      });
      S.detBound = true;
    }
  }
  function drawWindowText(d) {
    $("win-sentence").textContent = d.sentence;
    $("win-caps").textContent = d.caps.join(" "); show($("win-caps"), d.caps.length > 0);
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
    if (activeTab() !== "2" || !S.ov) { return; }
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

  // ------------------------------------------------------------------ 3 estimate the volume
  function loadCalibration() {
    api("GET", "/api/calibration").then(function (d) {
      clearError("3");
      var box = $("groups"); box.innerHTML = "";
      if (d.needs_manifest) {
        box.innerHTML = "<p class='reason'>This step needs a manifest. Start the viewer with: python -m suctionpeaks serve --manifest manifest.csv</p>";
        $("btn-run").disabled = true; show($("age"), false); return;
      }
      $("btn-run").disabled = false;
      $("age").textContent = d.age.join(" "); show($("age"), d.age.length > 0);
      if (!d.groups.length) { box.innerHTML = "<p class='reason'>The manifest has no recordings with a known amount, so there is nothing to calibrate.</p>"; }
      d.groups.forEach(function (g) {
        var div = document.createElement("div"); div.className = "group";
        var h = "<h2>" + esc(g.name) + "</h2>";
        if (g.calibrated) {
          h += "<p class='note'>Calibration made " + esc(g.made) + ": " + g.samples + " samples, " + g.recordings.length +
            " recordings, calibrated range " + esc(g.amount_min) + " to " + esc(g.amount_max) + " " + esc(g.unit) + ". Facts: " +
            (g.facts_confirmed ? "confirmed" : "NOT confirmed") + " (source: " + esc((g.sources || []).join("; ")) + ").</p>";
          if (g.mismatch) { h += "<div class='warn'>" + esc(g.mismatch) + "</div>"; }
          if (g.missing_figures && g.missing_figures.length) {
            h += "<p class='note'>Not in this report yet: " + esc(g.missing_figures.join(", ")) + ". Run everything makes " +
              (g.missing_figures.length === 1 ? "it" : "them") + ".</p>";
          }
        } else {
          h += "<p class='reason'>Not calibrated: " + esc(g.reason) + ".</p>";
        }
        div.innerHTML = h;
        if (g.calibrated && g.report) {
          var f = document.createElement("iframe");
          f.title = "Calibration report of " + g.name; f.src = g.report + "?t=" + Date.now();
          f.onload = function () {
            try { f.style.height = (f.contentDocument.documentElement.scrollHeight + 30) + "px"; } catch (e) { /* keep the default height */ }
          };
          div.appendChild(f);
        } else if (g.calibrated) {
          div.insertAdjacentHTML("beforeend", "<p class='reason'>The report of this group is missing. Press Run everything.</p>");
        }
        box.appendChild(div);
      });
    }).catch(function (e) { showError("3", e.message); });
  }
  $("btn-run").onclick = function () {
    clearError("3"); show($("run-line"), false);
    api("POST", "/api/run").then(function (d) {
      watchJob(d.job, function (j) {
        if (j.state === "done") { $("run-line").textContent = j.result.sentence; show($("run-line"), true); }
        loadCalibration(); loadRecordings();
      });
    }).catch(function (e) { showError("3", e.message); });
  };

  // ------------------------------------------------------------------ 4 predict a tumour size
  function loadSamples() {
    api("GET", "/api/predict/samples").then(function (d) {
      clearError("4");
      var sel = $("sample-select"), keep = sel.value; sel.innerHTML = "";
      if (d.mode === "folder") {
        $("btn-predict").disabled = true;
        $("reason").textContent = "This step needs a manifest. Start the viewer with: python -m suctionpeaks serve --manifest manifest.csv";
        show($("reason"), true); return;
      }
      $("btn-predict").disabled = !d.samples.length;
      var groups = [["Samples without a known amount", true], ["Samples with a known amount (to compare)", false]];
      groups.forEach(function (gr) {
        var list = d.samples.filter(function (s) { return s.blank === gr[1]; });
        if (!list.length) { return; }
        var og = document.createElement("optgroup"); og.label = gr[0];
        list.forEach(function (s) {
          var o = document.createElement("option"); o.value = s.sample;
          o.textContent = s.sample + " (" + s.group + (s.known ? ", known " + s.known : "") + "): " + s.ids.join(", ");
          og.appendChild(o);
        });
        sel.appendChild(og);
      });
      if (keep) { sel.value = keep; }
      if (!sel.value && sel.options.length) { sel.selectedIndex = 0; }
      if (S.wanted && S.wanted.tab === "4") {
        var want = S.wanted.name; S.wanted = null;
        sel.value = want;
        if (sel.value === want) { $("btn-predict").click(); }
      }
    }).catch(function (e) { showError("4", e.message); });
  }
  $("btn-predict").onclick = function () {
    var sample = $("sample-select").value;
    if (!sample) { return; }
    clearError("4"); show($("answer"), false); show($("reason"), false);
    api("POST", "/api/predict", { sample: sample }).then(function (d) {
      if (d.result) { drawAnswer(d.result); return; }
      watchJob(d.job, function (j) { if (j.state === "done") { drawAnswer(j.result); } });
    }).catch(function (e) { showError("4", e.message); });
  };
  function drawAnswer(r) {
    if (r.reason) { $("reason").textContent = r.reason; show($("reason"), true); show($("answer"), false); return; }
    show($("reason"), false);
    $("headline").textContent = r.headline;
    $("headline").classList.toggle("unreliable", !!r.not_reliable);
    $("known-line").textContent = r.known_line; show($("known-line"), !!r.known_line);
    $("answer-warn").innerHTML = r.warnings.map(esc).join("<br>"); show($("answer-warn"), r.warnings.length > 0);
    $("result-block").textContent = r.block;
    var img = $("predict-figure");
    if (r.figure) { img.src = r.figure; show(img, true); } else { show(img, false); }
    $("figure-problem").textContent = r.figure_problem || ""; show($("figure-problem"), !!r.figure_problem);
    $("text-file").href = r.text_file;
    show($("answer"), true);
  }
  $("add-link").onclick = function (ev) {
    ev.preventDefault(); goTab("1");
    setTimeout(function () { $("unlisted-title").scrollIntoView({ behavior: "smooth" }); }, 50);
  };

  // ------------------------------------------------------------------ start
  showTab(tabFromHash());
  loadRecordings();
  api("GET", "/api/info").then(function (d) {
    if (d.job && d.job.state === "running") { watchJob(d.job, function () { loadRecordings(); }); }
  }).catch(function () { /* the recordings list shows the problem */ });
})();
