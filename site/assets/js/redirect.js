// Preserve bookmarks to the previous multipage site.
(() => {
  const page = document.currentScript.dataset.page;
  const anchor = location.hash.slice(1);
  const routes = {
    developers: {
      "get-started": "developers/get-started",
      build: "developers/build",
      install: "developers/install",
      server: "developers/server",
      models: "developers/repack",
      repack: "developers/repack",
      cli: "developers/cli",
    },
    privacy: { questions: "privacy/questions", offline: "privacy/offline", "off-l2": "privacy/offline" },
  };
  const aliases = routes[page];
  // The tour and model picker now resolve their own section aliases.
  const destination = aliases
    ? (Object.hasOwn(aliases, anchor) ? aliases[anchor] : page)
    : (anchor ? page + "/" + anchor : page);
  location.replace("index.html" + location.search + "#" + destination);
})();
