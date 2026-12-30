(() => {
  "use strict";
  const $ = (s) => document.querySelector(s),
    $$ = (s) => [...document.querySelectorAll(s)],
    clamp = (x) => Math.min(1, Math.max(0, x)),
    ease = (x) => x * x * (3 - 2 * x),
    s = (a, b, x) => ease(clamp((x - a) / (b - a))),
    mix = (a, b, x) => a + (b - a) * x,
    fade = (el, n) => (el.style.opacity = clamp(n)),
    move = (el, x, y, k = 1) =>
      (el.style.transform = "translate3d(" + x + "px," + y + "px,0) scale(" + k + ")");
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  let reduce = motion.matches;
  const front = $("#front"),
    room = $("#room"),
    range = $("#range"),
    port = $("#portal"),
    camera = $("#camera"),
    icons = $$("#draw [data-icon]"),
    tint = $("#time"),
    back = $("#back"),
    motionToggle = $("#motion-toggle"),
    tourToggle = $("#tour-toggle"),
    replay = $("#again"),
    shots = $$("#preview img");
  const data = window.MF.FAMS.slice().sort((a, b) => a.disk - b.disk);
  const fits = window.MF.fits;
  const capacities = [8, 16, 24, 32];
  const modelIndex = (id) => data.findIndex((model) => model.id === id);
  let W,
    H,
    X,
    Y,
    B,
    L,
    A,
    T,
    mobile,
    screenIndex = -1,
    point = 0,
    prev = -1,
    theme = 0,
    tw = 0,
    ram = 16,
    chosen = modelIndex("gemma"),
    anim = null,
    last = 0,
    playing = false,
    paused = reduce,
    resumeAt = 0,
    expectedScroll = 0,
    pointerDown = false,
    shown = -1,
    active = 0;
  // Distribute the features between the cabin entrance and the mountain scene.
  const tourSpan = 7.8 - 2.78;
  const spacing = tourSpan / (shots.length - 1);
  const keys = shots.map((_, i) => 2.78 + i * spacing);
  const home = $("#home");

  // On touchscreens give each stop one viewport of natural scroll. Map just
  // this part of the page so the camera path and autoplay timing stay intact.
  const scrollSpan = matchMedia("(pointer: coarse)").matches ? shots.length - 1 : tourSpan;
  document.body.style.setProperty("--extra-scroll", (scrollSpan - tourSpan) * 100 + "svh");
  function mapTour(position, from, to) {
    const progress = clamp((position - keys[0]) / from);
    return position + progress * (to - from);
  }
  function scrollPoint() {
    return Math.min(10.5, Math.max(0, mapTour(scrollY / H, scrollSpan, tourSpan)));
  }

  const btn = (el, txt, fn) => {
    let b = document.createElement("button");
    b.textContent = txt;
    b.onclick = fn;
    $(el).append(b);
    return b;
  };
  const tabs = shots.map((shot, i) =>
    btn(".steps", shot.dataset.feature, () => {
      stopTour(6500);
      jump(keys[i]);
    }),
  );

  function details() {
    prev = -1;
    const f = data[chosen];
    $("#facts h2").textContent = f.short;
    $("#facts p").textContent = f.blurb;
    $("#facts strong").textContent = f.disk.toFixed(2) + " GB";
    const memory = fits(f, ram) ? f.minRam + " GB+ memory" : "Needs " + f.minRam + " GB of memory";
    $("#availability").textContent = [memory, f.base, f.sourceOnly && "Source builds only"].filter(Boolean).join(" · ");
    $$(".modes button").forEach((b, i) => b.setAttribute("aria-pressed", ram === capacities[i]));
    $$("#summits button").forEach((b, i) => {
      b.setAttribute("aria-pressed", i === chosen);
      b.style.opacity = fits(data[i], ram) || i === chosen ? 1 : 0.59;
    });
  }
  function selectMemory(r) {
    ram = r;
    chosen = modelIndex(r === 8 ? "pico" : r >= 32 ? "alto" : "gemma");
    details();
  }
  for (const r of capacities)
    btn(".modes", r + (r === 32 ? " GB+" : " GB"), () => {
      stopTour(6500);
      selectMemory(r);
    });
  data.forEach((m, i) => {
    function select() {
      stopTour(6500);
      chosen = i;
      details();
    }
    const b = btn("#summits", m.short, select);
    b.ariaLabel = m.short + ", " + m.minRam + " GB minimum" + (m.sourceOnly ? ", source builds only" : "");
    b.onpointerenter = (e) => {
      if (e.pointerType === "mouse") select();
    };
  });
  details();
  function size() {
    const old = H;
    W = $("#screen").clientWidth;
    H = $("#screen").clientHeight;
    mobile = matchMedia("(max-aspect-ratio:11/10),(max-width:760px)").matches;
    const portrait = mobile && H >= W;
    B = portrait ? Math.max(W * 1.04, H * 0.984) : Math.max(W, H * 1.42);
    L = portrait ? Math.max(W - B, W * 0.605 - B * 0.728) : W * 0.746 - B * 0.746;
    T = portrait ? H - B * 0.625 : 0;
    A = H - T;
    // One framing for all three pages, including the cabin zoom on small phones.
    if (W <= 600 && H >= W) {
      L += Math.min(0, W * 0.31 - H * 0.17);
      T += Math.max(0, Math.min(395 - H * 0.5, H * 0.07));
    }
    X = L + 0.728 * B;
    Y = T + 0.688 * A;
    Object.assign(camera.style, {
      width: B + "px",
      height: A + "px",
      left: L + "px",
      top: T + "px",
      transformOrigin: "72.8% 68.8%",
      maskImage: portrait ? "linear-gradient(transparent,black 30%)" : "none",
    });
    for (let el of $$("#water,#mountains,#sound")) {
      let d = Math.min(devicePixelRatio, 1.6),
        w = el.id == "water" ? B : W,
        h = el.id == "water" ? A : H;
      el.width = Math.round(w * d);
      el.height = Math.round(h * d);
      el.getContext("2d").scale(d, d);
    }
    if (old && !reading && point > 0) jump(point);
    prev = -1;
    render(point, 0);
  }
  const water = $("#water").getContext("2d"),
    wave = $("#sound").getContext("2d"),
    mount = $("#mountains").getContext("2d");
  let seed = 417;
  function rnd() {
    return (seed = (seed * 16807) % 2147483647) / 2147483647;
  }
  const glints = Array.from({ length: 270 }, () => [rnd(), rnd(), rnd() * 6.28, rnd()]);
  function lake(t, d) {
    water.clearRect(0, 0, B, A);
    const phase = clamp(d / 0.46);
    const setting = phase + 0.75 * phase ** 2 * (1 - phase);
    const sunX = mix(0.904, 0.32, setting);
    daylight(d, sunX, 0.16 + 0.517 * setting ** 2 + 0.034 * s(0.46, 0.55, d));
    for (let [x, y, k, v] of glints) {
      const f = 0.5 + 0.5 * Math.cos(k + t * (0.7 + v * 1.2)),
        spark = Math.pow(f, 4);
      if (x < 0.66 && y < 0.6 && d > 0.67) {
        water.fillStyle = "rgba(221,240,255," + (d - 0.67) * f + ")";
        water.fillRect(x * B, y * A, 1.3, 1.3);
      }
      const glow =
        Math.exp(-Math.pow((x - 0.738) * 13, 2)) * d +
        Math.exp(-Math.pow((x - sunX) * 13, 2)) * s(0, 0.39, d) * (1 - s(0.47, 0.75, d));
      water.fillStyle =
        "rgba(255," +
        (glow > 0.2 ? 165 : 242) +
        "," +
        (glow > 0.2 ? 63 : 202) +
        "," +
        spark * (0.17 + 0.4 * glow) +
        ")";
      water.fillRect(
        B * x + Math.sin(k + t * 0.8) * 5,
        A * (0.805 + 0.195 * y) + Math.sin(t + k),
        B * (0.001 + 0.015 * v) * f,
        0.5 + y * 1.3,
      );
    }
  }
  function lines(t) {
    wave.clearRect(0, 0, W, H);
    for (let i = 0; i < 31; i++) {
      let u = i / 30,
        amp = Math.sin(u * Math.PI);
      wave.strokeStyle = "rgba(128,215,196," + (0.025 + 0.15 * amp) + ")";
      wave.lineWidth = 0.8;
      wave.beginPath();
      wave.moveTo(-10, H * (0.47 + u * 0.47));
      wave.bezierCurveTo(
        W * 0.23,
        H * (0.95 - u * 0.2 + 0.08 * Math.sin(t + u)),
        W * 0.36,
        H * (0.28 + u * 0.8),
        W * 0.63,
        H * 0.73,
      );
      wave.bezierCurveTo(
        W * 0.91,
        H * (1.05 - u * 0.69),
        W * 0.89,
        H * (0.45 + 0.25 * Math.sin(u * 2 + t * 0.54)),
        W + 15,
        H * (0.18 + 0.59 * u),
      );
      wave.stroke();
    }
  }
  const peaks = $$("#summits button");
  function mountains(t, k) {
    mount.clearRect(0, 0, W, H);
    const compact = H < 650 && W > H;
    const baseline = compact ? 0.57 : mobile ? 0.636 : 0.66;
    const pts = data.map((f, i) => {
      let x = (0.1 + (0.8 * i) / (data.length - 1)) * W,
        h = (mobile ? 0.045 : 0.07) + (mobile ? 0.14 : 0.185) * Math.pow(f.disk / data.at(-1).disk, 0.56);
      let y = H * (baseline - k * h * (compact ? 0.73 : 1)) + (mobile && i % 2 ? -H * 0.052 : 0);
      Object.assign(peaks[i].style, {
        left: x + "px",
        top: y + "px",
        opacity: k * (fits(f, ram) || i === chosen ? 1 : 0.59),
      });
      if (peaks[i].dataset.layout != String(mobile)) {
        peaks[i].dataset.layout = String(mobile);
        peaks[i].textContent = mobile ? f.tiny : f.short;
      }
      return [x, y];
    });
    for (let j = 32; j >= 0; j--) {
      let u = j / 32,
        base = H * (baseline + u * 0.09),
        grad = mount.createLinearGradient(0, 0, W, 0);
      for (let [i, [x]] of pts.entries())
        grad.addColorStop(
          x / W,
          i === chosen
            ? "rgba(255,198,110," + (0.98 - 0.8 * u) + ")"
            : "rgba(123,218,212," + (fits(data[i], ram) ? 0.75 : 0.3) * (1 - 0.84 * u) + ")",
        );
      mount.lineWidth = j == 0 ? 1.6 : 0.78;
      mount.strokeStyle = grad;
      mount.beginPath();
      for (let x = 0; x <= W + 3; x += 4) {
        let h = 0;
        const xx =
          x + W * u * (0.027 * Math.sin((x / W) * 19 + u * 0.3) + 0.019 * Math.cos((x / W) * 8 + u * 1.6));
        for (let i = 0; i < pts.length; i++) {
          let [px, py] = pts[i],
            dist = (xx - px) / W;
          h = Math.max(
            h,
            (baseline * H - py) *
              Math.exp(-Math.pow(Math.abs(dist) * (18 + Math.cos(i * 82) * 3), 1.23)),
          );
        }
        let y =
          base -
          h * (1 - u * 0.8) +
          k *
            (Math.sin(x * 0.06 + u * 5 + t * 0.26) * 2.2 +
              Math.sin(x * 0.021 + u * 9 + t * 0.3) * 2.4 +
              Math.sin(x * 0.173 + u * 5) * 1.4 +
              Math.sin(x * 0.47 + u * 9) * 0.8 +
              Math.sin(x * 0.105 + u * 19) * 1.4);
        mount.lineTo(x, y);
      }
      mount.stroke();
    }
  }
  const skyLayers = [$("#day"), $("#dusk"), $("#night")];
  let skyReady = false;
  // The paintings include stationary birds and discs. Feather nearby sky over
  // them once, inside each layer, so the moving shapes only appear once.
  function patch(layer, x, y, width, height, dx, dy) {
    const image = layer.firstElementChild;
    const tile = document.createElement("canvas");
    tile.width = width;
    tile.height = height;
    Object.assign(tile.style, {
      left: (100 * x) / image.naturalWidth + "%",
      top: (100 * y) / image.naturalHeight + "%",
      width: (100 * width) / image.naturalWidth + "%",
      height: (100 * height) / image.naturalHeight + "%",
      maskImage: "radial-gradient(ellipse closest-side, black 72%, transparent)",
    });
    const ctx = tile.getContext("2d");
    ctx.drawImage(image, x + dx, y + dy, width, height, 0, 0, width, height);
    layer.append(tile);
    return tile;
  }

  function prepareSky() {
    if (!skyLayers.every((layer) => layer.firstElementChild.naturalWidth)) return;
    for (const layer of skyLayers) patch(layer, 1182, 158, 180, 120, -180, 0);
    patch(skyLayers[0], 1377, 102, 114, 114, -99, -80);
    patch(skyLayers[2], 1377, 107, 100, 100, -110, -95);
    // Follow the ridge cutting across the setting sun in the dusk painting.
    const horizon = patch(skyLayers[1], 446, 597, 120, 98, -95, 0);
    horizon.style.clipPath = "polygon(0 0,100% 0,100% 38%,74% 46%,22% 63%,0 70%)";
    skyReady = true;
  }

  function daylight(d, sunX, sunY) {
    if (!skyReady) return;
    const night = d > 0.55;
    const rise = s(0.55, 1, d);
    const x = night ? mix(0.696, 0.9005, rise) : sunX;
    const y = night ? mix(0.37, 0.158, Math.sqrt(rise)) : sunY;
    const r = B * (night ? 0.0168 : 0.0235);
    const light = night ? s(0, 0.16, rise) : 1 - s(0.46, 0.55, d);
    water.save();
    water.translate(B * x, A * y);
    water.globalAlpha = light;
    const halo = water.createRadialGradient(0, 0, r * 0.7, 0, 0, r * 5);
    halo.addColorStop(0, night ? "#95d6ff42" : "#ffcc5166");
    halo.addColorStop(1, night ? "#70aaff00" : "#ffa02500");
    water.fillStyle = halo;
    water.fillRect(-5 * r, -5 * r, 10 * r, 10 * r);
    if (night) {
      water.beginPath();
      water.arc(0, 0, r, 0, 2 * Math.PI);
      water.clip();
      water.drawImage(skyLayers[2].firstElementChild, 1400, 130, 54, 54, -r, -r, 2 * r, 2 * r);
    } else {
      // Let the disc slip below the sloping treeline, leaving the glow in the sky.
      const edge = (0.663 - (x - 0.32) * 0.43 - y) * A;
      water.beginPath();
      water.moveTo(-r, -r);
      water.lineTo(r, -r);
      water.lineTo(r, edge - 0.27 * r);
      water.lineTo(-r, edge + 0.27 * r);
      water.clip();
      water.fillStyle = "#fff4ab";
      water.beginPath();
      water.arc(0, 0, r, 0, 2 * Math.PI);
      water.fill();
    }
    water.restore();
  }

  function birds(t, d, evening) {
    if (!skyReady) return;
    const tt = reduce ? 0 : t;
    for (let i = 0; i < 2; i++) {
      const cycle = tt * 0.36 + i * 0.59,
        beat = tt * 6.6 + i * 2.1;
      const glide = Math.pow(0.5 + 0.5 * Math.cos(tt * 1.15 + i * 0.8), 2);
      const wing = Math.cos(beat) * (0.15 + 0.85 * glide);
      const x = 0.769 + 0.043 * i + 0.034 * Math.sin(cycle) - 0.037 * evening,
        y = 0.196 + i * 0.032 + 0.014 * Math.cos(cycle * 1.7) + 0.003 * wing;
      water.save();
      water.translate(B * x, A * y);
      water.rotate(-0.27 + 0.13 * Math.sin(cycle * 1.7));
      const f = (B / 1490) * (i ? 0.8 : 1);
      water.scale(f, f);
      water.globalAlpha = 0.95;
      water.fillStyle =
        "rgb(" +
        [11, 45, 49].map((n, j) => Math.round(mix(n, [198, 228, 229][j], s(0.56, 0.89, d)))).join(",") +
        ")";
      water.beginPath();
      water.moveTo(13, -1);
      water.quadraticCurveTo(9, -5, 3, -3);
      water.bezierCurveTo(-2, -8 - 5 * wing, -8, -7 - 7 * wing, -15, -6 - 9 * wing);
      water.quadraticCurveTo(-6, -5 - 6 * wing, -3, -1);
      water.lineTo(-16, 2);
      water.lineTo(-7, 2);
      water.lineTo(-13, 6);
      water.lineTo(-2, 3);
      water.quadraticCurveTo(-3, 7 + 6 * wing, -9, 11 + 7 * wing);
      water.quadraticCurveTo(0, 9 + 7 * wing, 5, 1);
      water.lineTo(13, -1);
      water.fill();
      water.restore();
    }
  }
  // Fetch the next window just before the tour or film needs it.
  function prepareShots(i) {
    shots[i].loading = "eager";
    if (shots[i + 1]) shots[i + 1].loading = "eager";
  }

  // Keep every screenshot at its native aspect ratio. Only opacity changes between states.
  function story(p) {
    const position = Math.max(0, Math.min(shots.length - 1, (p - keys[0]) / spacing));
    const i = Math.round(position);
    const u = position - i + 0.5;
    if (i !== screenIndex) {
      screenIndex = i;
      prepareShots(i);
      const { feature, caption } = shots[i].dataset;
      for (const icon of icons) icon.toggleAttribute("hidden", icon.dataset.icon !== feature);
      $("#words h2").textContent = feature;
      $("#words p").textContent = caption;
      $("#preview").ariaLabel = "Enlarge the " + feature + " screenshot";
      $("#preview").setAttribute("aria-description", shots[i].alt);
      tabs.forEach((b, j) => b.setAttribute("aria-pressed", i === j));
    }
    const enter = i === 0 || reduce ? 1 : s(0, 0.18, u),
      exit = i === shots.length - 1 || reduce ? 0 : s(0.84, 1, u);
    const visibility = enter - exit;
    fade($(".story"), visibility);
    move($(".story"), 0, reduce ? 0 : 16 * (1 - enter - exit));
    const split = reduce ? 1 : s(-0.14, 0.14, u);
    const coming = reduce || i === shots.length - 1 ? 0 : s(0.86, 1.14, u);
    active = i;
    shots.forEach((el, j) => {
      const alpha = j === i ? (i === 0 ? 1 : split) : j === i - 1 && split < 1 ? 1 : j === i + 1 ? coming : 0;
      if (!alpha && el.hidden) return;
      el.hidden = alpha === 0;
      fade(el, alpha);
      el.setAttribute("aria-hidden", j !== active);
    });
  }

  let lastGraph = -10,
    graphKey = "",
    deckTime = 0;
  let daylightLevel = 0,
    journey = null;
  function lightAt(target, travel) {
    if (travel) {
      journey = {
        from: daylightLevel,
        to: target,
        start: performance.now(),
        duration: 900 + 1850 * Math.abs(target - daylightLevel),
      };
    }
    if (!journey || reduce) return target;
    const u = clamp((performance.now() - journey.start) / journey.duration);
    const level = mix(journey.from, target, mix(u, ease(u), 0.6));
    if (u === 1) journey = null;
    return level;
  }
  function render(p, t, travel = false) {
    if (reading) p = 0;
    let dawn = reduce ? Number(p >= 9.75) : s(9.16, 10.43, p);
    const pp = p > 9.16 ? 0 : p;
    const target = reading
        ? reading === "privacy"
          ? 1
          : 0.46
        : p > 9.16
          ? 1 - dawn
          : Math.max(theme, s(0.025, 1.09, pp)),
      d = lightAt(target, travel),
      sunset = s(0, 0.46, d),
      dark = s(0.55, 1, d);
    daylightLevel = d;
    const into = s(1, 2.67, pp),
      zoom = Math.exp(3.42 * into),
      cx = mix(X, W * 0.5, s(0, 0.77, into)),
      cy = mix(Y, H * 0.5, s(0, 0.74, into));
    const q = reduce ? Number(pp >= 2) : s(1.4, 2.64, pp),
      z = reduce ? 1 : zoom,
      w = B * 0.096 * z,
      h = A * 0.152 * z;
    const end = reduce ? Number(p >= 8.57) : s(8.05, 8.93, p);
    const hero = p > 9 ? 0 : reduce ? 1 - q : 1 - s(0.06, 0.45, p),
      roomOn = p > 1.18 && end < 1;
    // Keep keyboard focus on playback as each scene swaps in its own control.
    const focused = document.activeElement;
    const followPlayback =
      (focused === motionToggle || focused === tourToggle || focused === replay) && focused.matches(":focus-visible");
    front.inert = hero < 0.3;
    room.inert = q < 0.93 || end > 0.1;
    range.inert = end < 0.9 || p > 9.38;
    $("#scene").hidden = q === 1;
    room.hidden = !roomOn;
    range.hidden = !end || dawn > 0.68;
    fade(front, hero);
    front.hidden = hero === 0;
    front.classList.toggle("dark", d > 0.28);
    front.classList.toggle("twilight", d > 0.28 && d < 0.83);
    if (hero > 0) move($(".intro"), 0, reduce ? 0 : -39 * (1 - hero));
    if (q < 1) {
      if (mobile) {
        let rgb = [255, 230, 184].map((v, i) =>
          Math.round(mix(mix(v, [45, 46, 76][i], sunset), [0, 19, 39][i], dark)),
        );
        $("#sky").style.background = "rgb(" + rgb.join(",") + ")";
      }
      fade(skyLayers[1], sunset);
      fade(skyLayers[2], dark);
      move(camera, cx - X, cy - Y, Math.min(10, z) * (p > 9.16 && !reduce ? 1 + 0.067 * (1 - dawn) : 1));
      lake(t, d);
      birds(t, d, sunset);
    }
    if (!reduce && pp > 1.26 && pp < 2.61) {
      port.hidden = false;
      const f = s(1.42, 1.78, pp) * (1 - s(2.19, 2.48, pp));
      Object.assign(port.style, {
        left: cx - w / 2 + "px",
        top: cy - h * 0.65 + "px",
        width: w + "px",
        height: h + "px",
        opacity: f,
      });
      $$("#panes path").forEach((el, j) =>
        el.setAttribute("transform", "translate(" + (j ? 1 : -1) * s(1.64, 2.17, pp) * 81 + ",0)"),
      );
      fade($("#panes"), 1 - s(1.65, 2.13, pp));
    } else port.hidden = true;
    let r = B * 0.25 * Math.min(z, 5);
    Object.assign($("#glow").style, {
      left: cx - r / 2 + "px",
      top: cy - r / 2 + "px",
      width: r + "px",
      height: r + "px",
      opacity: reduce ? 0 : s(0.25, 0.94, pp) * (1 - s(1.72, 2.06, pp)) * 0.47,
    });
    if (roomOn) {
      room.style.clipPath =
        reduce || q > 0.98
          ? "none"
          : "polygon(" +
            cx +
            "px " +
            (cy - h * 0.65) +
            "px," +
            (cx + w / 2) +
            "px " +
            (cy + h * 0.35) +
            "px," +
            (cx - w / 2) +
            "px " +
            (cy + h * 0.35) +
            "px)";
      fade(room, reduce ? q : s(1.44, 1.96, p));
      lines(t);
      story(p);
      move($("#inside"), 0, 0, reduce ? 1 : 0.125 + 0.875 * s(1.55, 2.6, p));
    }
    if (!range.hidden) {
      const reveal = s(9.13, 9.89, p);
      range.style.clipPath =
        reduce || end > 0.998 ? "none" : "ellipse(" + end * 126 + "% " + end * 107 + "% at 50% 101%)";
      fade(range, reduce ? 1 : 1 - reveal);
      let k = reduce ? 1 : s(8.11, 8.97, p);
      const id = [W, H, chosen, ram, k].join(",");
      if (id !== graphKey || t - lastGraph > 0.05 || t < lastGraph) {
        mountains(t, k);
        lastGraph = t;
        graphKey = id;
      }
      for (let ob of [$(".range"), $("#facts")]) {
        fade(ob, k * (1 - reveal));
        move(ob, 0, 35 * (1 - k) - reveal * 30);
      }
    }
    home.hidden = dawn < 0.51;
    home.inert = dawn < 0.85;
    motionToggle.hidden = !room.inert || !home.inert;
    if (followPlayback) {
      const next = !home.inert ? replay : room.inert ? motionToggle : tourToggle;
      if (next !== focused) next.focus({ preventScroll: true });
    }
    if (!home.hidden) {
      const a = s(0.54, 0.98, dawn);
      fade(home, a);
      move($("#home .intro"), 0, reduce ? 0 : 40 * (1 - a));
    }
    back.hidden = p < 0.12 || p >= 9.98;
    $("#hint").hidden = p >= 0.12;
    if (shown !== d > 0.5) {
      shown = d > 0.5;
      tint.ariaLabel = shown ? "Switch to day" : "Switch to night";
      tint.innerHTML =
        '<svg viewBox="0 0 24 24" width="21" height="21" stroke="currentColor" fill="none" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">' +
        (shown
          ? '<circle cx="12" cy="12" r="4"/><path d="M12 1V4M12 20V23M1 12H4M20 12H23M4 4L6 6M18 18L20 20M4 20L6 18M18 6L20 4"/>'
          : '<path d="M20 15A9 9 0 0 1 9 3A9 9 0 1 0 20 15Z"/>') +
        "</svg>";
    }
  }
  // A user gesture interrupts the current movement. Only an explicit pause
  // (or reduced motion) disables automatic progression across gestures.
  function stopTour(delay = 1200) {
    playing = false;
    anim = null;
    resumeAt = performance.now() + delay;
    prev = -1;
  }
  function jump(p) {
    point = p;
    scrollTo(0, H * mapTour(point, tourSpan, scrollSpan));
    expectedScroll = scrollY;
    prev = -1;
  }
  function topOfLake() {
    if (location.hash) history.replaceState(history.state, "", location.pathname + location.search);
    stopTour(6500);
    theme = tw = 0;
    jump(0);
  }
  function go(target, skip) {
    stopTour(6500);
    if (skip) {
      jump(target);
      render(point, reduce ? 0 : performance.now() * 0.001);
      tourToggle.focus({ preventScroll: true });
      return;
    }
    // Shortcuts to or from Models should skip intermediate screenshots.
    if (reduce || Math.max(point, target) > keys.at(-1)) {
      jump(target);
      if (!reduce)
        $("#screen").animate([{ opacity: 0.4 }, { opacity: 1 }], { duration: 420, easing: "ease-out" });
    } else {
      anim = {
        from: point,
        target,
        start: performance.now(),
        duration: Math.min(4100, 390 + Math.abs(point - target) * 975),
      };
    }
  }
  // Time in seconds, position in viewport heights and optional easing.
  const beats = [
    [0, 0],
    [1.7, 0],
    [4.25, 0.54],
    [6.4, 1.035],
    [11.1, 2.56, 0.38],
    [37.7, 8.02],
    [40.45, 9.02, 0.38],
    [43.1, 9.13],
    [47.5, 10.5, 0.38],
    [51, 10.5],
  ];
  function timeline(t) {
    let i = 1;
    while (i < beats.length - 1 && t > beats[i][0]) i++;
    const [a, x] = beats[i - 1],
      [b, y, easing = 0] = beats[i];
    const u = clamp((t - a) / (b - a));
    return mix(x, y, mix(u, ease(u), easing));
  }
  // Rejoin the existing camera path at the exact scroll position. The
  // eased transitions make a linear conversion from position to time jump.
  function startProgression() {
    let low = 1.7,
      high = 47.5;
    for (let i = 0; i < 20; i++) {
      const mid = (low + high) / 2;
      if (timeline(mid) < point) low = mid;
      else high = mid;
    }
    deckTime = low;
    playing = true;
  }
  function setPaused(value) {
    stopTour(0);
    paused = value;
    const label = paused ? "Resume tour" : "Pause tour";
    motionToggle.textContent = tourToggle.textContent = label;
  }
  motionToggle.onclick = tourToggle.onclick = () => setPaused(!paused);
  $("#screen").addEventListener("focusin", ({ target }) => {
    if (target.matches(":focus-visible") && target.closest("#front, #range, .steps, #preview, #back")) setPaused(true);
  });
  replay.onclick = () => {
    topOfLake();
    setPaused(false);
  };
  motion.onchange = (event) => {
    reduce = event.matches;
    if (reduce) for (const fade of fades) fade.finish();
    journey = null;
    if (reading) render(0, 0);
    setPaused(reduce);
  };
  tint.onclick = () => {
    stopTour(6500);
    tw = theme > 0.5 ? 0 : 1;
    if (point > 0) jump(0);
    if (reduce) theme = tw;
  };
  const full = $("#full");
  const pan = $("#full .pan");
  const zoom = $("#zoom");
  function setZoom(on, x = 0.5, y = 0.5) {
    full.classList.toggle("zoomed", on);
    zoom.textContent = on ? "Fit to window" : "Zoom in";
    pan.scrollLeft = pan.scrollWidth * x - pan.clientWidth / 2;
    pan.scrollTop = pan.scrollHeight * y - pan.clientHeight / 2;
  }
  function enlarge(image) {
    stopTour();
    $("#full img").src = image.src;
    $("#full img").alt = image.alt;
    full.showModal();
    setZoom(false);
  }
  $("#preview").onclick = () => enlarge(shots[active]);
  for (const figure of $$(".finder")) {
    figure.querySelector("button").onclick = () => enlarge(figure.querySelector("img"));
    figure.querySelector("figcaption").append($(".preview-controls span").cloneNode(true));
  }
  zoom.onclick = () => setZoom(!full.classList.contains("zoomed"));
  $("#full img").onclick = (e) => {
    const rect = e.target.getBoundingClientRect();
    setZoom(!full.classList.contains("zoomed"), (e.clientX - rect.x) / rect.width, (e.clientY - rect.y) / rect.height);
  };
  $("#close-preview").onclick = () => full.close();
  full.onclick = (e) => {
    if (e.target === full) full.close();
  };
  full.onclose = () => stopTour(6500);

  // Yield immediately to trackpads, touch, keyboard and scrollbar drags.
  for (const name of ["wheel", "touchmove"]) addEventListener(name, () => stopTour(), { passive: true });
  addEventListener("pointerdown", () => {
    pointerDown = true;
    stopTour();
  });
  for (const name of ["pointerup", "pointercancel"])
    addEventListener(name, () => {
      pointerDown = false;
      stopTour();
    });
  addEventListener("keydown", (e) => {
    if (full.open || film.open) return;
    if (reading) {
      if (e.key === "Escape") navigate("");
      return;
    }
    if (["PageDown", "PageUp", "ArrowDown", "ArrowUp", "End", "Home", "Tab"].includes(e.key)) stopTour();
    if (e.key === " " && e.target === document.body) {
      e.preventDefault();
      if (!e.repeat) setPaused(!paused);
    }
    if (e.key === "Escape") setPaused(true);
  });
  addEventListener("resize", size);
  document.addEventListener("visibilitychange", () => {
    pointerDown = false;
    stopTour(1800);
  });
  function frame(now) {
    const dt = last ? Math.min(0.08, Math.max(0, (now - last) / 1000)) : 0;
    last = now;
    requestAnimationFrame(frame);
    if (document.hidden || film.open || full.open) return;
    if (reading) {
      if (!reduce && guides.scrollTop < H) render(0, now * 0.001);
      return;
    }
    if (Math.abs(scrollY - expectedScroll) > 1) {
      expectedScroll = scrollY;
      stopTour();
    }
    if (anim) {
      const f = clamp((now - anim.start) / anim.duration);
      jump(mix(anim.from, anim.target, ease(f)));
      if (f === 1) stopTour(1800);
    } else if (playing) {
      // Allow time to read each caption, then resume the original camera speed.
      const speed = point < 2.6 || point > 9.13 ? 0.78 : point < 8.02 ? 0.23 : 0.54;
      deckTime += dt * speed * s(0, 650, now - resumeAt);
      jump(timeline(deckTime));
      if (deckTime >= 47.5) stopTour();
    } else {
      const wanted = scrollPoint();
      const delta = wanted - point;
      point =
        reduce || Math.abs(delta) < 0.00015
          ? wanted
          : point + Math.sign(delta) * Math.min(Math.abs(delta) * (1 - Math.exp(-dt * 10)), 1.8 * dt);
      if (!paused && !pointerDown && now >= resumeAt && Math.abs(delta) < 0.002 && point < 10.49) {
        startProgression();
      }
    }
    if (theme !== tw) {
      theme += Math.sign(tw - theme) * Math.min(dt / 3.45, Math.abs(tw - theme));
      prev = -1;
    }
    if (point !== prev || !reduce) {
      render(point, reduce ? 0 : now * 0.001);
      prev = point;
    }
  }
  const film = $("#film"),
    still = $("#still"),
    title = $("#caption"),
    viewport = $("#viewport");
  // The tour supplies the film's windows and captions. Leave four seconds for the end card.
  const secs = Number($("#scrub").max);
  const finale = secs - 4;
  const takes = shots.map((image, i) => [i * finale / shots.length, image, image.dataset.caption]);
  takes.push([finale, null, "Mference"]);
  let filmRequest = 0,
    filmTime = 0,
    filmClock = 0,
    filmLive = false,
    priorTake = -1;
  function appFrame(t) {
    const i = takes.findLastIndex(([start]) => t >= start);
    const [start, image, text] = takes[i];
    const end = takes[i + 1]?.[0] ?? secs;
    const enter = i === 0 ? 1 : s(start, start + 0.42, t);
    const exit = image ? s(end - 0.42, end, t) : 0;
    if (priorTake !== i) {
      title.textContent = text;
      priorTake = i;
      $("#fin").hidden = !!image;
      viewport.hidden = title.hidden = $(".film-note").hidden = !image;
      if (image) {
        prepareShots(i);
        const frame = image.cloneNode();
        frame.hidden = false;
        frame.removeAttribute("style");
        frame.removeAttribute("aria-hidden");
        still.replaceChildren(frame);
      }
    }
    if (!image) {
      fade($("#fin"), enter);
      move($("#fin"), 0, reduce ? 0 : (1 - enter) * 12);
      return;
    }
    fade(title, enter - exit);
    move(title, 0, reduce ? 0 : (1 - enter - exit) * 12);
    fade(viewport, enter - exit);
  }
  function reelTick(now) {
    if (!film.open || !filmLive) return;
    filmTime = Math.min(secs, filmTime + Math.max(0, Math.min(0.09, (now - filmClock) / 1000)));
    filmClock = now;
    appFrame(filmTime);
    $("#scrub").value = filmTime;
    if (filmTime >= secs) {
      filmLive = false;
      $("#freeze").textContent = "Replay";
      return;
    }
    filmRequest = requestAnimationFrame(reelTick);
  }
  function roll() {
    cancelAnimationFrame(filmRequest);
    filmLive = true;
    filmClock = performance.now();
    $("#freeze").textContent = "Pause";
    filmRequest = requestAnimationFrame(reelTick);
  }
  function showReel() {
    stopTour();
    filmTime = 0;
    film.showModal();
    appFrame(0);
    roll();
  }
  $("#freeze").onclick = () => {
    if (filmLive) {
      filmLive = false;
      $("#freeze").textContent = "Play";
    } else {
      if (filmTime === secs) filmTime = 0;
      roll();
    }
  };
  $("#scrub").oninput = (e) => {
    filmTime = +e.target.value;
    if (!filmLive) $("#freeze").textContent = filmTime === secs ? "Replay" : "Play";
    appFrame(filmTime);
  };
  $("#done").onclick = () => film.close();
  film.onclose = () => {
    stopTour(1800);
    filmLive = false;
    cancelAnimationFrame(filmRequest);
  };
  for (const b of $$("[data-step]")) b.onclick = () => go(Number(b.dataset.step), b.classList.contains("skip"));
  for (const b of $$("[data-home]")) b.onclick = topOfLake;
  for (const b of $$("[data-film]")) b.onclick = showReel;

  // The lake keeps moving while a guide is open. Its scroll position and the
  // reader's position in the product tour are independent.
  const guides = $("#guides");
  const originalTitle = document.title;
  const positions = new Map();
  let reading = "",
    displayedEntry = entryKey(),
    guideOrigin;
  // A visit needs its own ID even when the URL repeats. The Navigation API
  // may have no current entry during a multi-step traversal in Firefox.
  function newEntry() {
    return { entry: crypto.randomUUID?.() ?? Math.random() };
  }
  function entryKey() {
    // WebKit resets this to auto when a visitor changes the URL fragment.
    history.scrollRestoration = "manual";
    if (!history.state?.entry) history.replaceState({ ...history.state, ...newEntry() }, "");
    return history.state.entry;
  }
  function position() {
    return reading ? { point, guideTop: guides.scrollTop } : { point: scrollPoint() };
  }
  const featurePositions = new Map(shots.map((img, i) => [img.dataset.feature.toLowerCase(), keys[i]]));
  featurePositions.set("files", featurePositions.get("find"));
  featurePositions.set("inbox", featurePositions.get("mail"));

  // Only fade the foreground. A full-page snapshot would freeze the birds
  // and water and skip the intervening hours on the way to the next scene.
  let fades = [];
  function foreground() {
    if (reading) return [guides];
    return home.hidden ? [front, back] : [home];
  }
  function switchPage(change, instant, interior) {
    if (reduce || instant) return change();
    if (interior) {
      journey = null;
      if (!document.startViewTransition) return change();
      // Quick Back or Forward can replace a transition before it paints.
      document.startViewTransition(change).ready.catch((error) => {
        if (error.name !== "AbortError") throw error;
      });
      return;
    }
    const previous = fades;
    const outgoing = foreground().map((el) =>
      el.animate([{ opacity: getComputedStyle(el).opacity }, { opacity: 0 }], {
        duration: 240,
        easing: "ease-in",
        fill: "forwards",
      }),
    );
    for (const fade of previous) fade.cancel();
    fades = outgoing;
    outgoing[0].onfinish = () => {
      if (fades !== outgoing) return;
      for (const fade of fades) fade.cancel();
      if (reduce) return change();
      change(true);
      const { from, to, duration } = journey;
      // Keep dark text off the night sky and light text off the bright sky.
      const delay = to < 0.28 ? duration * 0.72 * s(0.25, 0.68, from) : from < 0.28 ? duration * 0.39 : 0;
      fades = foreground().map((el) =>
        el.animate([{ opacity: 0 }, { opacity: getComputedStyle(el).opacity }], {
          duration: 720,
          delay,
          easing: "ease-out",
          fill: "backwards",
        }),
      );
    };
  }

  function scrollGuide(section, instant, savedTop) {
    if (savedTop != null) {
      guides.scrollTo({ top: savedTop, behavior: "instant" });
      return;
    }
    const anchor = section && document.getElementById(section);
    const article = document.getElementById(reading);
    let top = 0;
    if (anchor && article.contains(anchor)) {
      top = guides.scrollTop + anchor.getBoundingClientRect().top - $(".guide-bar header").offsetHeight - 24;
    }
    guides.scrollTo({ top, behavior: instant || reduce ? "instant" : "smooth" });
  }

  function route({ initial = false, restore = false } = {}) {
    const [name, section] = location.hash.slice(1).split("/");
    const guide = name === "privacy" || name === "developers" ? name : "";
    // Back and Forward already changed history.state. Save the position of
    // the screen still on display under the key of the visit we're leaving.
    if (restore) positions.set(displayedEntry, position());
    const entry = entryKey();
    const saved = restore ? positions.get(entry) ?? history.state : null;
    const interior = name === "features" || name === "models" || (!reading && point > 1 && point < 9.98);
    if (reduce || interior || (guide && reading === guide)) {
      for (const fade of fades) fade.cancel();
      fades = [];
    }
    if (guide && reading === guide) {
      displayedEntry = entry;
      scrollGuide(section, false, saved?.guideTop);
      return;
    }
    stopTour(6500);
    switchPage((travel = false) => {
      const previous = reading;
      reading = guide;
      if (!previous && guide) guideOrigin = { entry: displayedEntry, control: document.activeElement };
      displayedEntry = entry;
      document.documentElement.classList.toggle("reading", Boolean(guide));
      $("#screen").inert = Boolean(guide);
      guides.hidden = !guide;
      document.title = guide
        ? (guide === "privacy" ? "Privacy" : "Developers") + " · Mference"
        : originalTitle;
      if (guide) {
        for (const article of $$("#guides article")) article.hidden = article.id !== guide;
        for (const link of $$("#guides nav a")) {
          if (link.hash === "#" + guide) link.setAttribute("aria-current", "page");
          else link.removeAttribute("aria-current");
        }
        document.getElementById(guide + "-title").focus({ preventScroll: true });
        scrollGuide(section, true, saved?.guideTop);
        guides.classList.toggle("scrolled", guides.scrollTop > 24);
      } else {
        if (name === "models") {
          const model = modelIndex(section === "muse" ? "alto" : section);
          if (model >= 0) {
            chosen = model;
            ram = data[chosen].minRam;
            details();
          } else if (section === "256" || capacities.includes(Number(section))) {
            selectMemory(Math.min(32, Number(section)));
          }
        }
        if (name === "top") topOfLake();
        else if (saved?.point != null) jump(saved.point);
        else if (name === "features") jump(featurePositions.get(section) ?? keys[0]);
        else if (name === "models") jump(9.04);
        else if (previous) jump(point);
      }
      render(point, reduce ? 0 : performance.now() * 0.001, travel);
      if (previous && (!name || entry === guideOrigin?.entry)) guideOrigin?.control?.focus({ preventScroll: true });
      prev = -1;
    }, initial, interior);
  }

  function navigate(hash) {
    if (location.hash !== hash) {
      history.replaceState({ ...history.state, ...position() }, "");
      positions.delete(displayedEntry);
      history.pushState(newEntry(), "", hash || location.pathname + location.search);
    }
    route();
  }
  for (const link of $$('a[href^="#"]')) {
    link.addEventListener("click", (e) => {
      if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
      e.preventDefault();
      navigate(link.hash);
    });
  }
  for (const button of $$("[data-exit]")) {
    button.onclick = () => navigate(button.dataset.exit === "top" ? "#top" : "");
  }
  // A history jump can land on a different visit with the same hash.
  addEventListener("popstate", () => {
    full.close();
    film.close();
    route({ restore: true });
  });
  setPaused(reduce);
  stopTour(6500);
  size();
  if (location.hash) route({ initial: true });
  Promise.allSettled(skyLayers.map((layer) => layer.firstElementChild.decode())).then(() => {
    prepareSky();
    render(point, reduce ? 0 : performance.now() * 0.001);
    prev = -1;
  });
  requestAnimationFrame(frame);
})();
