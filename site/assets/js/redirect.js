// Preserve bookmarks to the previous multipage site.
(() => {
  const page = document.currentScript.dataset.page;
  const anchor = location.hash.slice(1);
  const routes = {
    features: {
      chat: "features/files",
      find: "privacy/find",
      notes: "features/meetings",
      calendar: "features/calendar",
      mail: "features/mail",
      scan: "features/scan",
    },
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
    models: { 8: "models/8", 16: "models/16", 24: "models/24", 32: "models/32", 256: "models/256" },
  };
  const aliases = routes[page];
  const destination = Object.hasOwn(aliases, anchor) ? aliases[anchor] : page;
  location.replace("index.html" + location.search + "#" + destination);
})();
