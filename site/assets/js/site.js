/* Mference site behaviour. No dependencies; every block runs only when its markup is on the page. */
(function () {
  "use strict";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* nav */
  var top = $(".top");
  if (top) {
    var onScroll = function () { top.classList.toggle("scrolled", window.scrollY > 8); };
    onScroll(); window.addEventListener("scroll", onScroll, { passive: true });
    var btn = $(".menu-btn"), links = $(".links");
    if (btn && links) btn.addEventListener("click", function () {
      var open = links.classList.toggle("open"); btn.setAttribute("aria-expanded", open ? "true" : "false");
    });
  }

  /* reveal on scroll */
  var rv = $$(".reveal");
  if (rv.length && "IntersectionObserver" in window && !reduce) {
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("seen"); io.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px" });
    rv.forEach(function (el) { io.observe(el); });
  } else rv.forEach(function (el) { el.classList.add("seen"); });

  /* Find: a small sample index, matched by words and by meaning-ish synonyms */
  var INDEX = [
    { k: "PDF", n: "Lease 2026, signed.pdf", m: "Clause 14: one cat or dog under 25 lb", w: "lease clause pets pet cat dog apartment rent landlord" },
    { k: "Photo", n: "IMG_2041.heic", m: "Network: Fernway-5G, password on the router label", w: "wifi wi-fi password router network screenshot internet" },
    { k: "Audio", n: "Voice memo, Tuesday", m: "0:42 “the plumber can come Thursday”", w: "plumber leak sink voice memo audio thursday repair" },
    { k: "Photo", n: "Kenya trip 031.jpg", m: "A zebra at the water hole, sunset", w: "zebra animal safari kenya photo sunset trip" },
    { k: "Video", n: "Birthday 2025.mov", m: "1:18 blowing out the candles", w: "birthday cake candles video party" },
    { k: "Doc", n: "Board deck Q3.key", m: "Slide 9: hiring plan for Q4", w: "board deck hiring plan q3 q4 slides headcount" },
    { k: "PDF", n: "Passport scan.pdf", m: "Expires 14 March 2031", w: "passport expiry expires travel id document" }
  ];
  function search(q) {
    var words = q.toLowerCase().split(/[^a-z0-9-]+/).filter(function (w) { return w.length > 1; });
    if (!words.length) return [];
    return INDEX.map(function (it) {
      var s = 0; words.forEach(function (w) { if (it.w.indexOf(w) >= 0) s += 2; else if (it.n.toLowerCase().indexOf(w) >= 0) s += 1; });
      return { it: it, s: s };
    }).filter(function (x) { return x.s > 0; }).sort(function (a, b) { return b.s - a.s; }).slice(0, 3).map(function (x) { return x.it; });
  }
  function hitHTML(it) {
    return '<span class="k">' + it.k + '</span><b>' + it.n + '</b><em>' + it.m + '</em>';
  }

  $$("[data-finder]").forEach(function (box) {
    var input = $("input", box), out = $(".hits", box);
    function run() {
      var r = search(input.value);
      out.innerHTML = "";
      if (!r.length) { out.innerHTML = '<div class="hit"><span class="k">Tip</span><b>Try a phrase from the chips below</b></div>'; return; }
      r.forEach(function (it) { var d = document.createElement("div"); d.className = "hit"; d.innerHTML = hitHTML(it); out.appendChild(d); });
    }
    input.addEventListener("input", run);
    $$(".try button", box).forEach(function (b) { b.addEventListener("click", function () { input.value = b.textContent; run(); input.focus(); }); });
    run();
  });

  /* offline switch: flips every data-flow="out" row in the same scope; "local"
     rows stay on the Mac and "system" rows (Apple Mail and Calendar sync) are
     not paused by it */
  $$("[data-offline]").forEach(function (scope) {
    var sw = $(".switch", scope), sub = $("[data-offline-sub]", scope);
    function set(on) {
      sw.setAttribute("aria-checked", on ? "true" : "false");
      if (sub) sub.textContent = on ? sub.getAttribute("data-on") : sub.getAttribute("data-off");
      $$("[data-flow]", scope).forEach(function (row) {
        if (row.getAttribute("data-flow") !== "out") return;
        var tag = $(".tag", row), wire = $(".wire", row);
        tag.textContent = on ? (row.getAttribute("data-off-label") || "Off") : row.getAttribute("data-on-label");
        tag.className = "tag " + (on ? "off" : "ask");
        if (wire) wire.className = "wire" + (on ? " cut" : "");
        row.classList.toggle("cut", on);
      });
    }
    sw.addEventListener("click", function () { set(sw.getAttribute("aria-checked") !== "true"); });
    set(false);
  });

  /* memory picker (data.js) */
  var M = window.MF;
  $$("[data-models]").forEach(function (root) {
    if (!M) return;
    var seg = $(".seg", root), body = $("tbody", root);
    var cur = M.pickHost();
    M.HOSTS.forEach(function (h) {
      var b = document.createElement("button"); b.type = "button"; b.textContent = h.label; b.title = h.mac; b.dataset.id = h.id;
      b.addEventListener("click", function () { cur = h; M.setHash(h.id); update(); });
      seg.appendChild(b);
    });
    var fams = M.FAMS.slice();
    function update() {
      $$("button", seg).forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.id === cur.id ? "true" : "false"); });
      body.innerHTML = fams.filter(function (f) {
        return M.status(f, cur) === "fits";
      }).map(function (f) {
        return '<tr><td><strong>' + f.short + '</strong><small>' + f.blurb +
          '</small></td><td>' + f.maker + '</td><td>' + f.disk + ' GB</td></tr>';
      }).join("");
    }
    update();
  });

  /* copy buttons */
  $$("[data-copy]").forEach(function (b) {
    b.addEventListener("click", function () {
      var pre = document.getElementById(b.getAttribute("data-copy"));
      var text = pre.innerText.split("\n").filter(function (l) { return l.trim() && l.trim()[0] !== "#"; }).join("\n");
      (navigator.clipboard ? navigator.clipboard.writeText(text) : Promise.reject()).then(function () {
        b.textContent = "Copied"; setTimeout(function () { b.textContent = "Copy"; }, 1600);
      }, function () { b.textContent = "Select and copy"; });
    });
  });

  /* features sub-nav follows the section on screen */
  var sub = $$(".subnav a");
  if (sub.length && "IntersectionObserver" in window) {
    var map = {}; sub.forEach(function (a) { map[a.getAttribute("href").slice(1)] = a; });
    var so = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        sub.forEach(function (a) { a.classList.remove("on"); a.removeAttribute("aria-current"); });
        var a = map[e.target.id];
        if (a) { a.classList.add("on"); a.setAttribute("aria-current", "true"); a.scrollIntoView({ block: "nearest", inline: "nearest" }); }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    Object.keys(map).forEach(function (id) { var el = document.getElementById(id); if (el) so.observe(el); });
  }
})();
