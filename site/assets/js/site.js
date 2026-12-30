/* Mference site behaviour. No dependencies; every block runs only when its markup is on the page. */
(function () {
  "use strict";
  var $ = function (s, r) {
    return (r || document).querySelector(s);
  };
  var $$ = function (s, r) {
    return Array.prototype.slice.call((r || document).querySelectorAll(s));
  };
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
      ? "Search, browsing, connected tools, downloads and update checks are paused. Apple Mail and Calendar manage their own connections."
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
