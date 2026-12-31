/// The page reader's script (`BrowserPageReader`), after `BrowserCommonScript`.
///
/// Arguments: `first` (the number the first control gets), `maxControls`,
/// `maxText` (characters), ownWords (what Mference typed). Returns the reading as JSON (`BrowserPageReading`).
enum BrowserReaderScript {
    static let source = BrowserCommonScript.source + "\n" + #"""
    // MARK: Controls

    const of = (table, key) => Object.hasOwn(table, key) ? table[key] : undefined;
    const ROLES = {
      button: 'button', link: 'link', checkbox: 'checkbox', menuitemcheckbox: 'checkbox', switch: 'switch', radio: 'radio', menuitemradio: 'radio',
      tab: 'tab', menuitem: 'menuItem', option: 'option', treeitem: 'option', combobox: 'menu', listbox: 'menu', textbox: 'field', searchbox: 'field',
      slider: 'slider', spinbutton: 'field',
    };
    const BUTTONS = new Set(['button', 'submit', 'reset', 'image']);
    /** What a control is, or null. 'clickable' is a guess: something the page only styles or scripts as one. */
    const kindOf = (element, style, parentCursor) => {
      const tag = localName(element), role = of(ROLES, roleOf(element));
      if (tag === 'input') {
        const type = inputType(element);
        if (type === 'hidden') return null;
        if (BUTTONS.has(type)) return 'button';
        return { checkbox: role === 'switch' ? 'switch' : 'checkbox', radio: 'radio', file: 'file', range: 'slider' }[type] ?? 'field';
      }
      if (tag === 'textarea') return 'field';
      if (tag === 'select') return 'menu';
      // Whatever else it is called, its words are what was typed or chosen in it.
      if (isEditable(element)) return 'field';
      if (isDrawnMenu(element)) return 'menu';
      if (role) return role;
      if (tag === 'button') return 'button';
      if (tag === 'a' && has(element, 'href')) return 'link';
      if (tag === 'summary') return 'button';
      if (tag === 'label' || tag === 'body' || tag === 'html' || tag === 'iframe') return null;
      const focusable = has(element, 'tabindex') && Number(attribute(element, 'tabindex')) >= 0;
      if (has(element, 'onclick') || focusable || (style.cursor === 'pointer' && parentCursor !== 'pointer')) return 'clickable';
      return null;
    };

    labelsIn = new Map();

    // MARK: The walk

    const REGIONS = { main: 'main', dialog: 'dialog', alertdialog: 'dialog', alert: 'notice', status: 'notice', navigation: 'around', banner: 'around', contentinfo: 'around', complementary: 'around' };
    const TAGS = { dialog: 'dialog', main: 'main', nav: 'around', header: 'around', footer: 'around', aside: 'around' };
    /** The part of the page an element belongs to: 'main', a 'dialog', a 'notice', what is 'around' them, or just the 'page'. */
    const regionOf = (element, tag, outer, isInArticle) => {
      const isLive = /^(?:polite|assertive)$/.test(attribute(element, 'aria-live') ?? '');
      let own = attribute(element, 'aria-modal') === 'true' ? 'dialog' : of(REGIONS, roleOf(element)) ?? (isLive ? 'notice' : of(TAGS, tag));
      // Some pages announce their whole list of results this way: that is not a notice.
      if (own === 'notice' && textContent(element).length > 300) own = of(TAGS, tag);
      if (!own || outer === 'dialog' || outer === 'notice') return outer;
      // An article's own header is part of it.
      if (own === 'around' && (outer === 'main' || isInArticle)) return outer;
      return own;
    };
    /** The end of a site's name says whose it is. */
    const endOf = host => host.length > 100 ? '…' + host.slice(-100) : host;
    /** Characters of text that are looked at. */
    const MOST_LETTERS = 400000;
    const shownRoots = [document], found = [], embedded = new Set(), designMode = get(Document, 'designMode'), scrollHeight = get(Element, 'scrollHeight'), clientHeight = get(Element, 'clientHeight');
    let lines = [], line = null, visited = 0, letters = 0, isCut = false;
    const started = performance.now();
    const endLine = () => { if (line && line.text.trim()) lines.push(line); line = null; };
    const addText = (text, top, bottom, at) => {
      if (line && line.region !== at.region) endLine();
      line ??= { text: '', top, bottom, region: at.region, isPinned: at.isPinned };
      line.bottom = Math.max(line.bottom, bottom);
      line.text += text;
    };
    const isClear = color => /^rgba\(.*, 0(?:\.0\d*)?\)$|\/ 0(?:\.0\d*)?%?\)$/.test(color);
    /** Too small, without colour, or shown as dots or blurred by the page itself. */
    const isThin = style => parseFloat(style.fontSize) < 4 || isClear(style.color) || isClear(style.webkitTextFillColor) || !['none', '', undefined].includes(style.webkitTextSecurity);
    const isCutAway = style => /^inset\((?:.* )?(?:[5-9]\d|100)(?:\.\d+)?%|^circle\(0/.test(style.clipPath) || /opacity\(0(?:\.0\d*)?%?\)|blur\([^0]/.test(style.filter)
      || (style.position === 'absolute' && /^rect\((?:[01]px,? ?){4}\)$/.test(style.clip));

    const visitText = (node, at) => {
      if (!at.style || at.isFaint || at.isContent || at.style.visibility !== 'visible' || isThin(at.style)) return;
      let text = node.data;
      if (text.length > MOST_LETTERS - letters) { text = text.slice(0, MOST_LETTERS - letters); isCut = true; }
      letters += text.length;
      if (!/\S/.test(text)) { if (line && !line.text.endsWith(' ')) line.text += ' '; return; }
      const range = new Range();
      range.selectNodeContents(node);
      const place = range.getBoundingClientRect();
      if (place.width < 1 || place.height < 3 || place.right + at.view.scrollX <= 0 || (!at.isInScroller && place.bottom + at.view.scrollY <= 0)) return;
      const parts = /^(?:pre|break-spaces)/.test(at.style.whiteSpace) ? text.split('\n') : [text];
      // "$24" and a small raised "99" are not $2499.
      if (line && /\d$/.test(line.text) && /^\d/.test(text) && line.style !== at.style.fontSize + at.style.verticalAlign) line.text += /[$€£¥]\s?[\d,]+$/.test(line.text) ? '.' : ' ';
      const top = place.top + at.top, height = place.height / parts.length;
      parts.forEach((part, index) => { if (index) endLine(); addText(part.replace(/\s+/g, ' '), top + height * index, top + height * (index + 1), at); });
      if (line) line.style = at.style.fontSize + at.style.verticalAlign;
    };
    /** One odd element must not make the whole page unreadable. */
    const visit = (node, at) => { try { visitNode(node, at); } catch {} };
    const visitNode = (node, at) => {
      if (isCut) return;
      if (++visited > 40000 || at.depth > 600 || (visited % 200 === 0 && performance.now() - started > 1500)) { isCut = true; return; }
      if (nodeType(node) === 3) return visitText(node, at);
      if (!isElement(node)) return;
      const tag = localName(node);
      if (tag === 'br') return endLine();
      if (SILENT.has(tag) && tag !== 'select' && tag !== 'textarea') return;
      const style = at.view.getComputedStyle(node);
      if (style.display === 'none') {
        // A drawn checkbox whose real one is not even laid out: its label is all there is to see.
        const label = tag === 'input' && /^(?:checkbox|radio)$/.test(inputType(node)) && !at.isInert ? labelsOf(node)[0] : null;
        if (label) { const place = box(label); found.push({ element: node, kind: inputType(node), before: '', style, place, top: at.top + place.top, view: at.view, isFaint: true, region: at.region, outer: null }); }
        return;
      }
      const place = box(node);
      const isClipped = style.display !== 'inline' && style.display !== 'contents' && style.overflowX !== 'visible' && (place.width < 4 || place.height < 4);
      // A part that scrolls by itself: what is above its top is still on the page, and moves although the part does not.
      const isScroller = /^(?:auto|scroll)$/.test(style.overflowY) && scrollHeight(node) > clientHeight(node) + 1;
      const inner = {
        ...at, style, depth: at.depth + 1, region: regionOf(node, tag, at.region, at.isInArticle), isInArticle: at.isInArticle || tag === 'article',
        opacity: at.opacity * parseFloat(style.opacity), isFaint: at.isFaint || at.opacity * parseFloat(style.opacity) < 0.1 || isClipped || isCutAway(style), isInert: at.isInert || has(node, 'inert'),
        isPinned: !isScroller && (at.isPinned || style.position === 'fixed' || style.position === 'sticky'), isInScroller: at.isInScroller || isScroller,
      };
      if (tag === 'iframe') {
        if (inner.isFaint || style.visibility !== 'visible' || place.width < 40 || place.height < 20) return;
        const page = frameDocument(node), body = page && bodyOf(page);
        // An old kind of text editor: a whole document that is typed in.
        if (body && designMode(page) === 'on') return;
        if (body) {
          endLine();
          shownRoots.push(page);
          visit(body, { ...inner, top: at.top + place.top, view: viewOf(page), style: null, control: null, isInScroller: false });
          return endLine();
        }
        let host = ''; try { host = new URL(frameAddress(node)).hostname; } catch {}
        if (embedded.size < 5) embedded.add(host ? endOf(host) : 'an unknown site');
        return;
      }

      const shadow = shadowRoot(node);
      if (shadow) shownRoots.push(shadow);

      const kind = kindOf(node, style, at.style?.cursor);
      if (kind && !(kind === 'clickable' && (at.control || textContent(node).length > 300))) {
        const last = line?.text.trim() ? line : lines.at(-1)?.region === inner.region ? lines.at(-1) : null;
        inner.control = { element: node, kind, before: last?.text ?? '', near: [...lines.slice(-3), ...line ? [line] : []].map(one => one.text.slice(-300)).join('\n'), isInField: at.isInField, style, place, top: at.top + place.top, view: at.view, isFaint: inner.isFaint || inner.isInert, isInert: inner.isInert, region: inner.region, isInScroller: at.isInScroller, outer: at.control };
        found.push(inner.control);
      }
      if (tag === 'select' || tag === 'textarea') return;
      inner.isContent = at.isContent || isContent(node);
      // A menu can be drawn around a real field; what is inside a rich-text field is part of what was typed.
      inner.isInField = at.isInField || (inner.isContent && kind === 'field');

      const isCell = style.display === 'table-cell';
      if (isCell) { inner.isShortCell = textContent(node).length < 200; if (line?.text.trim()) line.text += ' | '; }
      const isBlock = !isCell && !/^(?:inline|contents|ruby)/.test(style.display);
      const breaks = isBlock && (!at.isShortCell || style.display === 'table-row');
      if (style.display === 'table-row') inner.isShortCell = false;
      if (breaks) endLine(); else if (line && (isBlock || /^inline-/.test(style.display))) line.text += ' ';
      const isClosed = tag === 'details' && !has(node, 'open');
      for (const child of children(node)) if (!isClosed || (isElement(child) && localName(child) === 'summary')) visit(child, inner);
      if (breaks) endLine(); else if (line && (isBlock || /^inline-/.test(style.display))) line.text += ' ';
    };
    const isShown = (control, element = control.element, depth = 0) => {
      const place = element === control.element ? control.place : box(element);
      if (place.width > 1 && place.height > 1) return place.right + control.view.scrollX > 0 && (control.isInScroller || place.bottom + control.view.scrollY > 0);
      // A link whose only content floats, or "display: contents", has no box of its own.
      return depth < 3 && [...children(element)].some(child => isElement(child) && isShown(control, child, depth + 1));
    };
    /** Sites hide the real box and draw their own beside it: its label is what the person sees. */
    const hasShownLabel = control => localName(control.element) === 'input' && ['checkbox', 'radio', 'switch'].includes(control.kind)
      && labelsOf(control.element).some(label => { const place = box(label); return place.width > 1 && place.height > 1 && getComputedStyle(label).visibility === 'visible'; });

    const body = bodyOf(document);
    if (body) visit(body, { view: window, top: 0, depth: 0, region: 'page', style: null, isFaint: false, isInert: false, isPinned: false, isInScroller: false, control: null, isShortCell: false, opacity: 1, isContent: false, isInField: false });
    endLine();

    // MARK: What was typed, before anything is said about the page

    const isButton = element => localName(element) === 'input' && BUTTONS.has(inputType(element));
    /** The words the person sees on it; none for a field or a menu, whose words are its contents. */
    const wordsOn = (element, kind) => isButton(element)
      ? squash(inputValue(element)) || squash(attribute(element, 'alt')) || { submit: 'Submit', reset: 'Reset' }[inputType(element)] || ''
      : ['input', 'select'].includes(localName(element)) || ['field', 'menu', 'slider'].includes(kind) ? '' : wordsIn(element);
    const isField = ({ element, kind }) => kind === 'field' || takesText(element);
    const isMenu = ({ element }) => localName(element) === 'select' || isDrawnMenu(element);
    /** Its label, the words on it, its title or its hint, or else the closest words the page offers. Not cleaned yet. */
    const nameOf = control => {
      const { element, kind, before } = control, isBox = ['checkbox', 'radio'].includes(localName(element) === 'input' ? inputType(element) : ''), parent = up(element);
      // Some pages repeat what is typed in the title or the label.
      const held = isField(control) ? contentOf(element) : '';
      const own = [labelled(element), wordsOn(element, kind), squash(attribute(element, 'title')), squash(attribute(element, 'placeholder'))]
        .map(one => held.length > 2 ? squash(one.replaceAll(held, ' ')) : one).find(Boolean);
      return own || (isBox && isElement(parent) && findIn(parent, 'input').length === 1 ? wordsIn(parent) : '')
        || clean(before, Infinity).slice(-80) || squash(attribute(element, 'name'));
    };
    for (const control of found.filter(one => isField(one) || one.kind === 'menu').slice(0, MOST_FIELDS)) judge(control.element, nameOf(control));
    /**
     * A menu tells what is chosen unless it may be a card's expiry: a month or a year, in a group for a card or on a page that
     * mentions one or has a menu of nothing but years to come.
     */
    let mention;
    const mentionsCard = () => mention ??= found.some(({ element }) => state.secrets.get(element) === 'card' || areYears(choicesOf(element)))
      || lines.some(one => kindBy(plain(one.text)) === 'card');
    const mayBeExpiry = (element, text) => {
      const isNumber = /^\d{1,2}$/.test(text) || isYear(text);
      if (isNumber && kindByHeading(element) === 'card') return true;
      const choices = choicesOf(element), months = choices.filter(one => /\d/.test(one)).map(one => parseInt(one));
      const isPart = choices.length === 0 ? isNumber
        : areYears(choices) || (months.length ? months.join() === '1,2,3,4,5,6,7,8,9,10,11,12' : choices.length === 12 || choices.length === 13);
      return (isPart || /^\d{1,2} ?\/ ?(?:20)?\d\d$/.test(text)) && mentionsCard();
    };
    const expiry = found.filter(isMenu).slice(0, MOST_FIELDS).map(one => [one.element, contentOf(one.element)])
      .filter(([element, text]) => state.secrets.get(element) === 'card' || mayBeExpiry(element, text)).map(([, text]) => text);
    const roots = everyRoot(shownRoots);
    noteTyped(roots, ownWords);
    for (const { element } of found) if (state.secrets.has(element)) note(state.secrets.get(element), contentOf(element));
    for (const month of expiry) for (const year of expiry) if (/^\d{1,2}\b/.test(month) && isYear(year)) note('card', `${parseInt(month)}/${year}`);
    // For what is done on the page afterwards.
    state.roots = roots;
    for (const { element, near } of found) state.near.set(element, near ?? '');
    // A card number can be drawn in pieces, each a line of nothing but digits: in a card's own groups, or as all the digits there are.
    const digitsOf = one => { const text = squash(one.text); return /^\d{1,7}$/.test(text) ? text : ''; };
    for (let i = 0, end; i < lines.length; i = end + 1) {
      for (end = i; end < lines.length && digitsOf(lines[end]); end++);
      const pieces = lines.slice(i, end), digits = pieces.map(digitsOf);
      const hide = (from, to) => { if (isCardNumber(digits.slice(from, to).join(''))) for (const one of pieces.slice(from, to)) one.text = '[hidden]'; };
      if (pieces.length > 1) hide(0, pieces.length);
      for (let from = 0; from < pieces.length; from++) for (const groups of ['4,4,4,4', '4,6,5', '4,6,4']) {
        const to = from + groups.split(',').length;
        if (digits.slice(from, to).map(one => one.length).join() === groups) hide(from, to);
      }
    }
    // A list of years with a gap in it says which one was chosen, also in one line or with a tick beside it.
    const yearsOf = one => { const years = one.text.match(/\d+/g) ?? []; return !/\p{L}/u.test(one.text) && years.every(isYear) ? years : []; };
    for (let i = 0, end; i < lines.length; i = end + 1) {
      for (end = i; end < lines.length && yearsOf(lines[end]).length; end++);
      const list = lines.slice(i, end), years = list.flatMap(yearsOf);
      if (years.length > 1 && years.some(one => clean(one, 9) !== one)) for (const one of list) one.text = '[hidden]';
    }
    // A code is drawn that way too: one box for each sign, or a dash between two groups.
    const signsOf = one => { const text = bare(one.text).toLowerCase(); return /^[\p{L}\p{N}]{1,8}$/u.test(text) ? text : /^[^\p{L}\p{N}]{0,3}$/u.test(text) ? '' : null; };
    const signs = codes.size ? lines.map(signsOf) : [];
    for (let i = 0; i < signs.length; i++) {
      if (!signs[i]) continue;
      for (let end = i, drawn = ''; end < signs.length && signs[end] !== null && drawn.length <= 12; end++) {
        drawn += signs[end];
        if (codes.has(drawn)) { for (const one of lines.slice(i, end + 1)) one.text = '[hidden]'; break; }
      }
    }

    // Where the reading stops, a copy of what was typed can be cut in two, also between lines, and half of it is not recognised.
    // So the end goes, after every whole copy is hidden.
    for (let left = 400; isCut && left > 0 && lines.length;) {
      const last = lines.at(-1), whole = withoutSecrets(squash(last.text));
      last.text = whole.slice(0, -left);
      if (!last.text) lines.pop();
      left -= whole.length;
    }

    // MARK: What to report

    const visible = found.filter(control => !control.isInert && !control.isInField).filter(control => (!control.isFaint && control.style.visibility === 'visible' && isShown(control)) || hasShownLabel(control));
    // A guess that holds a real control is only its container.
    const containers = new Set();
    for (const control of visible) for (let outer = control.outer; outer; outer = outer.outer) if (outer.kind === 'clickable') containers.add(outer);
    const shown = visible.filter(control => !containers.has(control));
    const distance = control => {
      const bottom = control.top + control.place.height;
      const away = control.top > innerHeight ? control.top - innerHeight : bottom < 0 ? 1e7 - bottom : 0;
      return control.region === 'dialog' ? away - 1e9 : away;
    };
    const kept = new Set([...shown].sort((a, b) => distance(a) - distance(b)).slice(0, maxControls));
    const chosen = shown.filter(control => kept.has(control));

    const flag = (element, key) => { const value = attribute(element, key); return value === null ? undefined : value === 'true' || value === 'mixed' ? true : value === 'false' ? false : undefined; };
    /** Characters left for the choices of all menus together. */
    let room = 6000;
    const describe = control => {
      const { element, kind } = control, tag = localName(element), type = tag === 'input' ? inputType(element) : '';
      const label = labelled(element), words = wordsOn(element, kind), hint = squash(attribute(element, 'placeholder')), name = nameOf(control);
      const report = { kind, name: clean(name, 160) };
      if (control.region === 'around') report.isAround = true;
      const letters = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
      // The label a page gives its scripts and the words the person sees can disagree.
      if (label && words && letters(label) !== letters(words)) report.shownAs = clean(words, 160);

      // What a field holds is never told, only whether it holds something. The exceptions are all here.
      if (isField(control) || isMenu(control)) {
        const text = contentOf(element), secret = judge(element, name);
        const isTold = mayTell(element, text) || (isMenu(control) ? !mayBeExpiry(element, text) : ['date', 'time', 'datetime-local'].includes(type));
        report.isFilled = text !== '';
        if (secret) report.secret = secret;
        else if (text && isTold && withoutSecrets(text) === text) report.value = cut(text, 200);
        if (hint && hint !== name && !text) report.hint = clean(hint, 80);
        if (type && !['text', 'password'].includes(type)) report.type = type;
      }
      const options = tag === 'select' ? selectOptions(element) : [], choices = Array.from({ length: Math.min(options.length, 1000) }, (_, i) => options[i]);
      if (tag === 'select') {
        const open = choices.filter(one => !one.disabled && squash(one.label)), first = open.slice(0, 30), told = first.map(one => clean(one.label, 60));
        report.choiceCount = open.length + options.length - choices.length;
        // Which number is missing from a list would tell which one was chosen, or typed elsewhere.
        if (!first.some((one, i) => numberIn(one.label) && told[i].includes('[hidden]'))) report.choices = told.filter(one => (room -= one.length) > 0);
      }
      const isOn = ['checkbox', 'radio', 'switch'].includes(kind) ? (tag === 'input' ? inputChecked(element) : flag(element, 'aria-checked') ?? false) : flag(element, 'aria-pressed') ?? flag(element, 'aria-selected');
      // Which card, or which month of its expiry, is chosen among boxes or drawn choices.
      if (kindBy(plain(name)) !== 'card' && !(kind === 'option' && mayBeExpiry(element, name))) report.isOn = isOn;
      if (kind === 'file') report.isFilled = inputFiles(element)?.length > 0;
      report.isOpen = tag === 'summary' ? has(up(element), 'open') : flag(element, 'aria-expanded');
      if (matches(element, ':disabled') || flag(element, 'aria-disabled')) report.isDisabled = true;
      if (matches(element, ':required') || flag(element, 'aria-required')) report.isRequired = true;
      if (flag(element, 'aria-invalid')) report.isInvalid = true;
      if (kind === 'link') report.isPlainLink = tag === 'a' && /^https?:/i.test(linkAddress(element)) && !['onclick', 'download', 'ping'].some(key => has(element, key))
        && !/^#|^javascript:/i.test(squash(attribute(element, 'href')));
      if (tag === 'a' && has(element, 'href')) {
        try {
          const to = new URL(linkAddress(element));
          if (!/^https?:$/.test(to.protocol)) report.leadsTo = to.protocol.slice(0, 40);
          else {
            if (to.hostname !== location.hostname) report.leadsTo = clean(endOf(to.hostname), 120);
            report.address = addressOf(to);
          }
        } catch {}
      }
      return report;
    };
    /**
     * Where a link leads, for opening it. Not for a place on this page, nor with what looks like a sign-in or a copy of what was
     * typed in it: the reading tells neither, and without it the address leads elsewhere.
     */
    const addressOf = to => {
      const text = to.href, page = one => one.replace(/#.*$/s, '');
      if (page(text) === page(location.href) || text.length > 400 || to.username || to.password) return;
      // As a site may read it, too: "%40" is an "@", "+" can be a space, and one address can stand in another, so again and again.
      const spelled = new Set([text]);
      for (const one of spelled) {
        if (spelled.size > 40) return;
        spelled.add(one.replace(/\+/g, ' ')).add(one.replace(/(?:%[0-9a-f]{2})+/gi, run => {
          try { return decodeURIComponent(run); } catch { return run.replace(/%(..)/g, (_, byte) => String.fromCharCode(parseInt(byte, 16))); }
        }));
      }
      const isClean = [...spelled].every(one => clean(one, Infinity) === squash(one)
        && !/[?&#;][^=?&#;]*(?:(?:token|session|auth|csrf|signature|passw|passcode|secret|credential|sess_?id|saml|assertion)[^=?&#;]*|sid|sig|jwt|pwd|otp|key(?:_?id)?\]?)=/i.test(one));
      return isClean ? text : undefined;
    };
    let number = first;
    const controls = chosen.map(control => {
      state.controls.set(number, new WeakRef(control.element));
      state.faces.set(control.element, faceOf(control.element));
      // The last few readings' numbers: older ones mean nothing any more.
      if (state.controls.size > maxControls * 4) state.controls.delete(state.controls.keys().next().value);
      const report = { number: number++, kind: control.kind, name: '' };
      try { Object.assign(report, describe(control)); } catch {}
      return report;
    });
    // The same for a list the page draws, wherever its choices stand: with one number, all of that length are hidden.
    const numbers = chosen.map((control, i) => isField(control) || isMenu(control) ? '' : numberIn(nameOf(control)));
    const hiddenLengths = new Set(numbers.filter((one, i) => one && controls[i].name.includes('[hidden]')).map(one => one.length));
    numbers.forEach((one, i) => { if (one && hiddenLengths.has(one.length)) Object.assign(controls[i], { name: '[hidden]', shownAs: undefined, isOn: undefined }); });
    // Three buttons called "Add to cart" say nothing: add the words around each.
    const alike = Map.groupBy(controls.map((report, index) => ({ report, element: chosen[index].element })), one => one.report.kind + '\n' + one.report.name);
    for (const group of alike.values()) {
      if (group.length < 2) continue;
      for (const { report, element } of group) {
        let around = element;
        for (let next = up(around), i = 0; isElement(next) && i < 12; next = up(next), i++) {
          if (group.some(other => other.element !== element && contains(next, other.element))) break;
          around = next;
        }
        if (around !== element) { const words = clean(wordsIn(around, element, 200), 100); if (words) report.near = words; }
      }
    }

    const size = list => list.reduce((sum, one) => sum + one.text.length, 0);
    const from = (...regions) => lines.filter(one => regions.includes(one.region));
    let text = from('main');
    if (size(text) < 200) text = from('main', 'page');
    if (size(text) < 200) text = from('main', 'page', 'around');
    // A long paragraph in pieces, so the part that fits is read instead of none of it.
    // Each piece stands about where its share of the paragraph is, or scrolling would skip the middle.
    text = text.flatMap(one => {
      const whole = clean(one.text, Infinity);
      let before = 0;
      return (whole.match(/.{1,1000}(?:\s|$)|.{1,1000}/gu) ?? []).map(piece => {
        const top = one.top + (one.bottom - one.top) * before / whole.length;
        before += piece.length;
        return { text: piece.trim(), top, isPinned: one.isPinned };
      });
    });
    const urgent = from('dialog', 'notice').map(one => clean(one.text, 500)).filter(Boolean).join('\n');
    // A long page is read from where it is scrolled to, and its last part whole.
    const length = part => part.reduce((sum, one) => sum + one.text.length + 1, 0);
    let start = 0;
    if (length(text) > maxText) {
      // A bar that stays in view while the page scrolls says nothing about where that is, unless all of it stays.
      const moves = text.some(one => !one.isPinned);
      start = text.findIndex(one => one.top >= 0 && !(moves && one.isPinned));
      if (start < 0) start = text.length;
      if (text.slice(0, start).every(one => one.isPinned)) start = 0;
      // Scrolling could not bring what is unread into view. Not once the page shows something else there.
      const { moved, at, index, words } = state.goesOn ?? {};
      if (index < text.length && text[index].text === words && Math.abs(at - moved.deref()?.scrollTop) < 1) start = index;
      let rest = length(text.slice(start));
      while (start > 0 && rest + text[start - 1].text.length + 1 <= maxText) rest += text[--start].text.length + 1;
    }
    let end = start, used = 0;
    while (end < text.length && used + text[end].text.length <= maxText) used += text[end++].text.length + 1;

    // Where the text goes on, so that scrolling can move on to it (`BrowserScrollScript`).
    state.next = end < text.length ? text[end].top + scrollY : null;
    state.unread = end < text.length ? { index: end, words: text[end].text } : null;
    const height = scroller(document)?.scrollHeight ?? 0;
    const readable = path => { try { return decodeURIComponent(path); } catch { return path; } };
    return JSON.stringify({
      address: /^https?:$/.test(location.protocol) ? clean(location.origin + readable(location.pathname), 300) : location.protocol,
      title: clean(titleOf(document), 200),
      controls, controlCount: shown.length, embedded: [...embedded].map(host => clean(host, 120)),
      urgent: cut(urgent, 2000), text: text.slice(start, end).map(one => one.text).join('\n'),
      startsLater: start > 0, endsEarlier: end < text.length, isCut,
      isAtTop: scrollY <= 1, isAtBottom: scrollY + innerHeight >= height - 1,
    // Half an emoji is not text: the app could not read the answer.
    }, (key, value) => typeof value === 'string' ? value.toWellFormed() : value);
    """#
}
