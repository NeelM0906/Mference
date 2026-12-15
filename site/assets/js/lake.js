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
    draw = $("#draw"),
    tint = $("#time"),
    controls = $(".controls"),
    shots = $$("#preview img"),
    meter = $("#track");
  const legend = [
    [
      "Today",
      "Is it nine<br> already?",
      "Standup at nine, budget review at two. Open Mference to see what’s coming up and find an hour to think.",
      '<path d="M4 72H148M27 81H121M48 90H95M17 64L45 36L70 60L105 21L144 64"/><path class="hot" d="M58 46A22 22 0 1 1 94 31M66 9L62 2M44 21L35 16M92 10L99 2"/>',
    ],
    [
      "Meetings",
      "Who’s on<br> support?",
      "Ana’s got Monday and Tuesday. The meeting recap has the launch date and both of Leo’s to-dos, too.",
      '<path d="M8 37V50M18 26V61M28 13V74M38 20V67M48 31V56M58 26V61M68 11V76M78 4V83M88 18V69M98 28V59M108 20V67M118 34V53M128 26V61M138 34V53M148 39V48"/><path class="hot" d="M58 26V61M68 11V76M78 4V83M88 18V69M98 28V59M47 94H108"/>',
    ],
    [
      "Mail",
      "Thursday<br> works, Priya.",
      "Priya wants to move the review. The draft says yes to Thursday and promises the numbers by Wednesday night. Read it over, then send.",
      '<path d="M14 30L76 59L138 30V74L76 99L14 74ZM14 74L59 51M138 74L94 51M14 30L28 22M138 30L124 22"/><path class="hot" d="M28 36V5H124V36M42 18H83M42 27H110M55 36H99"/>',
    ],
    [
      "Files",
      "I thought it<br> was 30 days.",
      "It’s 60, in writing. Ask how much notice you need to give. Mference finds the clause in your lease.",
      '<path d="M10 45L68 72L144 42V68L68 98L10 71ZM68 72V98M18 49V26L65 48V70M73 65V47L135 23V46M24 28V18L71 40M80 43L131 23V14L93 29"/><path class="hot" d="M40 25V5L91 26V56M50 17L81 30M50 24L73 34"/>',
    ],
    [
      "Scan",
      "Oh, right.<br> The croissant.",
      "That explains the $14.04. Drop in the café receipt and Mference fills in the date, total and tax for your expense report.",
      '<path d="M18 28V9H39M114 9H135V28M18 69V88H39M114 88H135V69M45 92V4H108V92L98 85L88 92L77 85L66 92L56 85ZM55 17H94M55 25H84M56 59H76M86 59H97M56 69H68M81 69H97"/><path class="hot" d="M8 43H144M40 46H113"/>',
    ],
    [
      "Calendar",
      "Lunch with<br> Ana stays.",
      "Design crit ends at eleven. Lunch is at half past twelve. There’s that quiet hour you were looking for.",
      '<path d="M16 18Q16 10 24 10H128Q136 10 136 18V84Q136 92 128 92H24Q16 92 16 84ZM16 31H136M40 2V19M112 2V19M30 47H41M57 47H68M84 47H95M111 47H122M30 65H41M57 65H68M111 65H122M30 81H41M57 81H68"/><circle class="hot" cx="90" cy="66" r="11"/><path class="hot" d="M85 66L89 70L96 62"/>',
    ],
  ];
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
    chosen = 3,
    anim = null,
    last = 0,
    playing = false,
    paused = reduce,
    resumeAt = 0,
    expectedScroll = 0,
    pointerDown = false,
    shown = -1,
    active = 0;
  // Positions of the six feature tabs, in viewport heights.
  const keys = [2.78, 3.95, 4.95, 5.95, 6.95, 7.8],
    home = $("#home"),
    demo = $("#demo");
  const initial = [0, 1, 3, 5, 7, 10],
    final = [0, 2, 4, 6, 9, 10],
    labels = [
      [],
      ["Open recap", "See recording"],
      ["Write a draft", "See original email"],
      ["Show the answer", "See the question"],
      ["Read receipt", "Start again"],
      [],
    ];
  const taps = [[], [0.23, 0.616], [0.46, 0.775], [0.937, 0.413], [0.5, 0.633], []];
  const tabs = () => $$(".steps button");
  demo.onclick = () => {
    let i = screenIndex;
    go(active === final[i] ? i + 2.55 : i + 2.99);
  };

  const btn = (el, txt, fn) => {
    let b = document.createElement("button");
    b.textContent = txt;
    b.onclick = fn;
    $(el).append(b);
    return b;
  };
  legend.forEach((a, i) => btn(".steps", a[0], () => go(keys[i])));
  const data = window.MF.FAMS.slice();
  data.sort((a, b) => a.disk - b.disk);
  const fits = (f, r) => window.MF.status(f, { ram: r }) === "fits";
  function details() {
    prev = -1;
    const f = data[chosen];
    $("#facts").innerHTML =
      "<div><h2>" +
      f.short +
      "</h2><p>" +
      f.blurb +
      "</p></div><div><small>Install size</small><strong>" +
      f.disk +
      " GB</strong></div>";
    $$(".modes button").forEach((b, i) => b.setAttribute("aria-pressed", ram == [8, 16, 24, 32][i]));
    $$("#summits button").forEach((b, i) => {
      b.setAttribute("aria-pressed", i === chosen);
      b.style.opacity = fits(data[i], ram) || i === chosen ? 1 : 0.59;
    });
  }
  for (let r of [8, 16, 24, 32])
    btn(".modes", r + " GB", () => {
      stopTour(6000);
      ram = r;
      chosen = data.findLastIndex((f) => fits(f, r));
      details();
    });
  data.forEach((m, i) => {
    let b = btn("#summits", m.short, () => {
      stopTour(6000);
      chosen = i;
      details();
    });
    b.ariaLabel = m.short + " model";
    b.onpointerenter = (e) => {
      if (e.pointerType == "mouse") {
        chosen = i;
        details();
      }
    };
  });
  details();
  function size() {
    const old = H;
    W = $("#screen").clientWidth;
    H = $("#screen").clientHeight;
    mobile = matchMedia("(max-aspect-ratio:11/10),(max-width:760px)").matches;
    B = mobile ? Math.max(W * 1.04, H * 0.984) : Math.max(W, H * 1.42);
    L = mobile ? W * 0.605 - B * 0.728 : W * 0.746 - B * 0.746;
    T = mobile ? H - B * 0.625 : 0;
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
      maskImage: mobile ? "linear-gradient(transparent,black 30%)" : "none",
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
    const pts = data.map((f, i) => {
      let x = (0.085 + (0.83 * i) / (data.length - 1)) * W,
        h = (mobile ? 0.045 : 0.07) + (mobile ? 0.14 : 0.185) * Math.pow(f.disk / data.at(-1).disk, 0.56);
      let y = H * ((mobile ? 0.636 : 0.66) - k * h) + (mobile && i % 2 ? -H * 0.052 : 0);
      Object.assign(peaks[i].style, {
        left: x + "px",
        top: y + "px",
        opacity: k * (fits(f, ram) || i === chosen ? 1 : 0.59),
      });
      if (peaks[i].dataset.layout != String(mobile)) {
        peaks[i].dataset.layout = String(mobile);
        peaks[i].textContent = mobile
          ? { minicpm1b: "1B", minicpm: "2B", minicpm15b: "15B", inkling: "Inkling" }[f.id] || f.short
          : f.short;
      }
      return [x, y];
    });
    for (let j = 32; j >= 0; j--) {
      let u = j / 32,
        base = H * ((mobile ? 0.636 : 0.66) + u * 0.09),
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
            ((mobile ? 0.636 : 0.66) * H - py) *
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
  // Keep every screenshot at its native aspect ratio. Only opacity changes between states.
  function story(p) {
    const i = Math.min(5, Math.max(0, Math.floor(p - 2.25))),
      a = legend[i],
      u = p - i - 2.25;
    if (i !== screenIndex) {
      screenIndex = i;
      draw.innerHTML = a[3];
      $("#words h2").innerHTML = a[1];
      $("#words p").textContent = a[2];
      tabs().forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      demo.hidden = !labels[i].length;
    }
    const enter = i === 0 || reduce ? 1 : s(0, 0.18, u),
      exit = i === 5 || reduce ? 0 : s(0.84, 1, u);
    const visibility = enter - exit;
    fade($(".story"), visibility);
    move($(".story"), 0, reduce ? 0 : 16 * (1 - enter - exit));
    draw.style.setProperty("--offset", 450 * (1 - (reduce || i === 0 ? 1 : s(0, 0.27, u))));
    const show = reduce ? Number(u > 0.47) : s(0.435, 0.595, u);
    let current = initial[i],
      next = final[i],
      ratio = show;
    if (i === 4 && !reduce) {
      if (u < 0.54) {
        next = 8;
        ratio = s(0.35, 0.45, u);
      } else {
        current = 8;
        ratio = s(0.54, 0.665, u);
      }
    }
    active = ratio < 0.5 ? current : next;
    if (labels[i].length) demo.textContent = labels[i][Number(active === final[i])];
    tabs().forEach((b, j) =>
      b.style.setProperty("--width", (j === i ? Math.min(100, Math.max(8, 100 * u)) : 0) + "%"),
    );
    const split = reduce ? 1 : s(-0.14, 0.14, u);
    const coming = reduce || i === 5 ? 0 : s(0.86, 1.14, u);
    for (let j = 0; j < shots.length; j++) {
      let alpha = 0;
      if (j === current) alpha = 1;
      if (j === next && next !== current) alpha = ratio;
      if (i > 0 && u < 0.14) {
        if (j === final[i - 1]) alpha = 1;
        if (j === initial[i]) alpha = split;
      }
      if (i < 5 && j === initial[i + 1]) alpha = coming;
      let el = shots[j];
      if (!alpha && el.hidden) continue;
      el.hidden = alpha === 0;
      fade(el, alpha);
      el.setAttribute("aria-hidden", j !== active);
    }
    const tap = $("#tap");
    if (taps[i].length && !reduce) {
      const beat = s(0.275, 0.365, u) * (1 - s(0.39, 0.53, u));
      Object.assign(tap.style, {
        opacity: beat,
        left: taps[i][0] * 100 + "%",
        top: taps[i][1] * 100 + "%",
        transform: "translate(-50%,-50%) scale(" + (0.45 + 1.2 * s(0.335, 0.53, u)) + ")",
      });
    } else tap.style.opacity = 0;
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
    if (!home.hidden) {
      const a = s(0.54, 0.98, dawn);
      fade(home, a);
      move($("#home .intro"), 0, reduce ? 0 : 40 * (1 - a));
    }
    controls.hidden = p >= 9.98;
    controls.classList.toggle("at-start", p < 0.12);
    $("#hint").hidden = p >= 0.12;
    meter.value = p;
    meter.style.setProperty("--progress", (p * 100) / 10.5 + "%");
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
    scrollTo(0, H * point);
    expectedScroll = scrollY;
    prev = -1;
  }
  function topOfLake() {
    if (location.hash) history.replaceState(null, "", location.pathname + location.search);
    stopTour(6500);
    theme = tw = 0;
    jump(0);
  }
  function go(target) {
    stopTour();
    // Returning from the footer shouldn't rewind every demo.
    if (reduce || point >= 9.98) {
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
  // Seconds and scroll positions in viewport heights. Each workspace occupies one height.
  const beats = [
    [0, 0],
    [1.7, 0],
    [4.25, 0.54],
    [6.4, 1.035],
    [11.1, 2.65],
    [12.8, 3],
    [13.85, 3.36],
    [17.85, 4.07],
    [18.85, 4.36],
    [22.85, 5.07],
    [23.85, 5.36],
    [28.35, 6.07],
    [29.35, 6.36],
    [33.85, 7.07],
    [34.85, 7.36],
    [37.7, 8.02],
    [40.45, 9.02],
    [43.1, 9.13],
    [47.5, 10.5],
    [51, 10.5],
  ];
  function timeline(t) {
    let i = 1;
    while (i < beats.length - 1 && t > beats[i][0]) i++;
    let [a, x] = beats[i - 1],
      [b, y] = beats[i];
    let u = clamp((t - a) / (b - a));
    if (i === 4 || i === 15 || i === 17) u = mix(u, ease(u), 0.38);
    return mix(x, y, u);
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
    $("#play").classList.toggle("is-paused", paused);
    $("#play").ariaLabel = paused ? "Resume automatic scrolling" : "Pause automatic scrolling";
  }
  $("#play").onclick = () => setPaused(!paused);
  $("#again").onclick = () => {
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
  meter.oninput = () => {
    stopTour();
    jump(+meter.value);
  };
  const full = $("#full");
  $("#preview").onclick = () => {
    stopTour();
    $("#full img").src = shots[active].src;
    $("#full img").alt = shots[active].alt;
    full.showModal();
  };
  full.onclick = () => full.close();
  full.onclose = () => stopTour(1800);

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
      // Give each example about nine seconds. Keep the camera moving
      // through transitions, easing in gently after each interruption.
      const speed = point < 2.6 || point > 9.13 ? 0.78 : 0.54;
      deckTime += dt * speed * s(0, 650, now - resumeAt);
      jump(timeline(deckTime));
      if (deckTime >= 47.5) stopTour();
    } else {
      const wanted = Math.min(10.5, Math.max(0, scrollY / H));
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
  // Each take defines start time, initial and final captures, caption, and crossfade point.
  const takes = [
    [0, 0, 0, "Your own AI, on your Mac.", 0.47],
    [3.25, 1, 2, "Who’s on support next Monday?", 0.34],
    [9.35, 3, 4, "Thursday works, Priya.", 0.36],
    [15.65, 5, 6, "I thought it was 30 days.", 0.34],
    [22.6, 7, 9, "Oh, right. The croissant.", 0.33],
    [28.9, 10, 10, "Lunch with Ana stays.", 0.44],
    [33.25, 0, 0, "Mference", 0.5],
  ];
  let filmRequest = 0,
    filmTime = 0,
    filmClock = 0,
    filmLive = false,
    priorTake = -1;
  const secs = 37;
  const plates = shots.map((im) => {
    let copy = im.cloneNode();
    copy.hidden = true;
    copy.removeAttribute("style");
    copy.removeAttribute("aria-hidden");
    still.append(copy);
    return copy;
  });
  function appFrame(t) {
    const i = Math.max(
        0,
        takes.findLastIndex((k) => t >= k[0]),
      ),
      [start, inID, outID, text, cut] = takes[i];
    const duration = (takes[i + 1]?.[0] || secs) - start;
    const u = clamp((t - start) / duration),
      amp = i === 0 ? 1 : s(0, 0.42, t - start),
      out = i === 6 ? 0 : s(duration - 0.42, duration, t - start);
    if (priorTake !== i) {
      title.textContent = text;
      priorTake = i;
      $("#fin").hidden = i !== 6;
      viewport.hidden = i === 6;
      title.hidden = i === 6;
    }
    const blend = s(cut, cut + 0.065, u);
    if (i === 6) {
      fade($("#fin"), amp);
      move($("#fin"), 0, reduce ? 0 : (1 - amp) * 12);
      return;
    }
    fade(title, amp - out);
    move(title, 0, reduce ? 0 : (1 - amp - out) * 12);
    fade(viewport, amp - out);
    plates.forEach((im, j) => {
      let a = j === inID ? 1 : j === outID ? blend : 0;
      if (i === 4) {
        if (j === 8) a = s(0.28, 0.34, u);
        if (j === 9) a = s(0.445, 0.51, u);
      }
      if (!a && im.hidden) return;
      im.hidden = a === 0;
      fade(im, a);
    });
    const loc = taps[i] || [],
      spot = $("#spot");
    if (loc.length && !reduce) {
      const v = i === 4 ? 0.275 : cut;
      const tapPhase = s(v - 0.13, v - 0.03, u) * (1 - s(v - 0.02, v + 0.06, u));
      Object.assign(spot.style, {
        opacity: tapPhase,
        left: loc[0] * 100 + "%",
        top: loc[1] * 100 + "%",
        transform: "translate(-50%,-50%) scale(" + (0.4 + 1.3 * s(v - 0.07, v + 0.055, u)) + ")",
      });
    } else fade(spot, 0);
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
  for (const b of $$("[data-step]")) b.onclick = () => go(Number(b.dataset.step));
  for (const b of $$("[data-home]")) b.onclick = topOfLake;
  for (const b of $$("[data-film]")) b.onclick = showReel;

  // The lake keeps moving while a guide is open. Its scroll position and the
  // reader's position in the product tour are independent.
  const guides = $("#guides");
  const originalTitle = document.title;
  let reading = "",
    originControl;
  const featurePositions = new Map(legend.map(([name], i) => [name.toLowerCase(), keys[i]]));

  // Only fade the foreground. A full-page snapshot would freeze the birds
  // and water and skip the intervening hours on the way to the next scene.
  let fades = [];
  function foreground() {
    if (reading) return [guides];
    return home.hidden ? [front, controls] : [home];
  }
  function switchPage(change, instant, interior) {
    if (reduce || instant) return change();
    if (interior) {
      journey = null;
      if (document.startViewTransition) document.startViewTransition(change);
      else change();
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

  function scrollGuide(section, instant) {
    const anchor = section && document.getElementById(section);
    const article = document.getElementById(reading);
    let top = 0;
    if (anchor && article.contains(anchor)) {
      top = guides.scrollTop + anchor.getBoundingClientRect().top - $(".guide-bar header").offsetHeight - 24;
    }
    guides.scrollTo({ top, behavior: instant || reduce ? "instant" : "smooth" });
  }

  function route(initial = false) {
    const [name, section] = location.hash.slice(1).split("/");
    const guide = name === "privacy" || name === "developers" ? name : "";
    const interior = name === "features" || name === "models" || (!reading && point > 1 && point < 9.98);
    if (reduce || interior || (guide && reading === guide)) {
      for (const fade of fades) fade.cancel();
      fades = [];
    }
    if (guide && reading === guide) {
      scrollGuide(section, false);
      return;
    }
    stopTour(6500);
    switchPage((travel = false) => {
      const previous = reading;
      reading = guide;
      if (!previous && guide) originControl = document.activeElement;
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
        scrollGuide(section, true);
        guides.classList.toggle("scrolled", guides.scrollTop > 24);
      } else {
        if (previous) jump(history.state?.point ?? point);
        if (name === "features") jump(featurePositions.get(section) ?? keys[0]);
        if (name === "models") {
          // The last preset includes every model available at higher capacities.
          const capacity = section === "256" ? "32" : section;
          const filter = $$(".modes button").find((b) => b.textContent === capacity + " GB");
          if (filter) filter.click();
          jump(9.04);
        }
        if (name === "top") topOfLake();
        if (previous && !name) originControl?.focus({ preventScroll: true });
      }
      render(point, reduce ? 0 : performance.now() * 0.001, travel);
      prev = -1;
    }, initial, interior);
  }

  function navigate(hash) {
    if (location.hash !== hash) {
      if (!reading) history.replaceState({ point }, "", location.href);
      history.pushState({ point }, "", hash || location.pathname + location.search);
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
  history.scrollRestoration = "manual";
  addEventListener("hashchange", () => route());
  setPaused(reduce);
  stopTour(6500);
  size();
  if (location.hash) route(true);
  Promise.allSettled(skyLayers.map((layer) => layer.firstElementChild.decode())).then(() => {
    prepareSky();
    render(point, reduce ? 0 : performance.now() * 0.001);
    prev = -1;
  });
  requestAnimationFrame(frame);
})();
