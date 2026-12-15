/* Mference site behaviour. No dependencies; every block runs only when its markup is on the page. */
(function () {
  "use strict";
  var $ = function (s, r) {
    return (r || document).querySelector(s);
  };
  var $$ = function (s, r) {
    return Array.prototype.slice.call((r || document).querySelectorAll(s));
  };
  /* Find: a small sample index, matched by words and by meaning-ish synonyms */
  var INDEX = [
    {
      k: "PDF",
      n: "Lease 2026, signed.pdf",
      m: "Clause 14: one cat or dog under 25 lb",
      w: "lease clause pets pet cat dog apartment rent landlord",
    },
    {
      k: "Photo",
      n: "IMG_2041.heic",
      m: "Network: Fernway-5G, password on the router label",
      w: "wifi wi-fi password router network screenshot internet",
    },
    {
      k: "Audio",
      n: "Voice memo, Tuesday",
      m: "0:42 “the plumber can come Thursday”",
      w: "plumber leak sink voice memo audio thursday repair",
    },
    {
      k: "Photo",
      n: "Kenya trip 031.jpg",
      m: "A zebra at the water hole, sunset",
      w: "zebra animal safari kenya photo sunset trip",
    },
    {
      k: "Video",
      n: "Birthday 2025.mov",
      m: "1:18 blowing out the candles",
      w: "birthday cake candles video party",
    },
    {
      k: "Doc",
      n: "Board deck Q3.key",
      m: "Slide 9: hiring plan for Q4",
      w: "board deck hiring plan q3 q4 slides headcount",
    },
    {
      k: "PDF",
      n: "Passport scan.pdf",
      m: "Expires 14 March 2031",
      w: "passport expiry expires travel id document",
    },
  ];
  function search(q) {
    var words = q
      .toLowerCase()
      .split(/[^a-z0-9-]+/)
      .filter(function (w) {
        return w.length > 1;
      });
    if (!words.length) return [];
    return INDEX.map(function (it) {
      var s = 0;
      words.forEach(function (w) {
        if (it.w.indexOf(w) >= 0) s += 2;
        else if (it.n.toLowerCase().indexOf(w) >= 0) s += 1;
      });
      return { it: it, s: s };
    })
      .filter(function (x) {
        return x.s > 0;
      })
      .sort(function (a, b) {
        return b.s - a.s;
      })
      .slice(0, 3)
      .map(function (x) {
        return x.it;
      });
  }
  function hitHTML(it) {
    return '<span class="k">' + it.k + "</span><b>" + it.n + "</b><em>" + it.m + "</em>";
  }

  $$("[data-finder]").forEach(function (box) {
    var input = $("input", box),
      out = $(".hits", box);
    function run() {
      var r = search(input.value);
      out.innerHTML = "";
      if (!r.length) {
        out.innerHTML =
          '<div class="hit"><span class="k">Tip</span><b>Try a phrase from the chips below</b></div>';
        return;
      }
      r.forEach(function (it) {
        var d = document.createElement("div");
        d.className = "hit";
        d.innerHTML = hitHTML(it);
        out.appendChild(d);
      });
    }
    input.addEventListener("input", run);
    $$(".try button", box).forEach(function (b) {
      b.addEventListener("click", function () {
        input.value = b.textContent;
        run();
        input.focus();
      });
    });
    run();
  });

  const guides = $("#guides");
  guides.addEventListener(
    "scroll",
    () => {
      guides.classList.toggle("scrolled", guides.scrollTop > 24);
    },
    { passive: true },
  );
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.add("entered");
          observer.unobserve(entry.target);
        }
      },
      { root: guides },
    );
    $$(".spread").forEach((el) => observer.observe(el));
  }

  const toggle = $("#offline-switch");
  const status = $("#network-state");
  const initialState = status.textContent;
  toggle.onclick = () => {
    const offline = toggle.getAttribute("aria-checked") !== "true";
    toggle.setAttribute("aria-checked", String(offline));
    $(".network").classList.toggle("offline", offline);
    status.textContent = offline
      ? "Web search, new downloads and update checks are paused. Apple Mail and Calendar manage their own connections."
      : initialState;
    for (const label of $$("[data-online]")) label.textContent = offline ? "Paused" : label.dataset.online;
  };

  for (const block of $$(".commands pre")) {
    const code = $("code", block);
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = "Copy";
    button.setAttribute("aria-live", "polite");
    let timer;
    button.onclick = async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = "Copied";
      } catch {
        const selection = window.getSelection();
        selection.selectAllChildren(code);
        button.textContent = "Selected";
      }
      clearTimeout(timer);
      timer = setTimeout(() => (button.textContent = "Copy"), 1900);
    };
    block.append(button);
  }
})();
