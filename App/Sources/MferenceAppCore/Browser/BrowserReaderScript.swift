/// The page reader's script (`BrowserPageReader`), after `BrowserCommonScript`.
///
/// Arguments: `first` (the number the first control gets), `maxControls`,
/// `maxText` (characters). Returns the reading as JSON (`BrowserPageReading`).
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
    const roleOf = element => squash(attribute(element, 'role')).toLowerCase().split(' ')[0];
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
      // Whatever else it is called, its words are what was typed in it.
      if (isEditable(element)) return 'field';
      if (role) return role;
      if (tag === 'button') return 'button';
      if (tag === 'a' && has(element, 'href')) return 'link';
      if (tag === 'summary') return 'button';
      if (tag === 'label' || tag === 'body' || tag === 'html' || tag === 'iframe') return null;
      const focusable = has(element, 'tabindex') && Number(attribute(element, 'tabindex')) >= 0;
      if (has(element, 'onclick') || focusable || (style.cursor === 'pointer' && parentCursor !== 'pointer')) return 'clickable';
      return null;
    };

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
    const roots = [document], found = [], embedded = new Set(), designMode = get(Document, 'designMode'), scrollHeight = get(Element, 'scrollHeight'), clientHeight = get(Element, 'clientHeight');
    let lines = [], line = null, visited = 0, isCut = false;
    const started = performance.now();
    const endLine = () => { if (line && line.text.trim()) lines.push(line); line = null; };
    const addText = (text, top, at) => {
      if (line && (line.region !== at.region || line.fields !== at.fields)) endLine();
      line ??= { text: '', top, region: at.region, isPinned: at.isPinned, fields: at.fields };
      line.text += text;
    };
    const isClear = color => /^rgba\(.*, 0(?:\.0\d*)?\)$|\/ 0(?:\.0\d*)?%?\)$/.test(color);
    const isThin = style => parseFloat(style.fontSize) < 4 || isClear(style.color) || isClear(style.webkitTextFillColor);
    const isCutAway = style => /^inset\((?:[5-9]\d|100)(?:\.\d+)?%|^circle\(0/.test(style.clipPath) || /opacity\(0(?:\.0\d*)?%?\)/.test(style.filter)
      || (style.position === 'absolute' && /^rect\((?:[01]px,? ?){4}\)$/.test(style.clip));

    const visitText = (node, at) => {
      if (!at.style || at.isFaint || at.style.visibility !== 'visible' || isThin(at.style)) return;
      const text = node.data;
      if (!/\S/.test(text)) { if (line && !line.text.endsWith(' ')) line.text += ' '; return; }
      const range = new Range();
      range.selectNodeContents(node);
      const place = range.getBoundingClientRect();
      if (!place.width || !place.height || place.right + at.view.scrollX <= 0 || (!at.isInScroller && place.bottom + at.view.scrollY <= 0)) return;
      const parts = /^(?:pre|break-spaces)/.test(at.style.whiteSpace) ? text.split('\n') : [text];
      // "$24" and a small raised "99" are not $2499.
      if (line && /\d$/.test(line.text) && /^\d/.test(text) && line.style !== at.style.fontSize + at.style.verticalAlign) line.text += /[$€£¥]\s?[\d,]+$/.test(line.text) ? '.' : ' ';
      parts.forEach((part, index) => { if (index) endLine(); addText(part.replace(/\s+/g, ' '), place.top + at.top, at); });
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
        const label = tag === 'input' && /^(?:checkbox|radio)$/.test(inputType(node)) && !at.isInert ? inputLabels(node)?.[0] : null;
        if (label) { const place = box(label); found.push({ element: node, kind: inputType(node), before: { text: '', near: '' }, fields: at.fields, style, place, top: at.top + place.top, view: at.view, isFaint: true, region: at.region, outer: null }); }
        return;
      }
      const place = box(node);
      const isClipped = style.display !== 'inline' && style.display !== 'contents' && style.overflowX !== 'visible' && (place.width <= 1 || place.height <= 1);
      // A part that scrolls by itself: what is above its top is still on the page, and moves although the part does not.
      const isScroller = /^(?:auto|scroll)$/.test(style.overflowY) && scrollHeight(node) > clientHeight(node) + 1;
      const inner = {
        ...at, style, depth: at.depth + 1, region: regionOf(node, tag, at.region, at.isInArticle), isInArticle: at.isInArticle || tag === 'article',
        isFaint: at.isFaint || parseFloat(style.opacity) < 0.1 || isClipped || isCutAway(style), isInert: at.isInert || has(node, 'inert'),
        isPinned: !isScroller && (at.isPinned || style.position === 'fixed' || style.position === 'sticky'), isInScroller: at.isInScroller || isScroller,
      };
      if (tag === 'iframe') {
        if (inner.isFaint || style.visibility !== 'visible' || place.width < 40 || place.height < 20) return;
        const page = frameDocument(node), body = page && bodyOf(page);
        // An old kind of text editor: a whole document that is typed in.
        if (body && designMode(page) === 'on') return;
        if (body) {
          endLine();
          roots.push(page);
          visit(body, { ...inner, top: at.top + place.top, view: viewOf(page), style: null, control: null, isInScroller: false });
          return endLine();
        }
        let host = ''; try { host = new URL(frameAddress(node)).hostname; } catch {}
        if (embedded.size < 5) embedded.add(host ? endOf(host) : 'an unknown site');
        return;
      }
      const shadow = shadowRoot(node);
      if (shadow) roots.push(shadow);

      const kind = kindOf(node, style, at.style?.cursor);
      if (kind && !(kind === 'clickable' && (at.control || textContent(node).length > 300))) {
        const recent = [...lines.slice(-3).filter(one => one.region === inner.region), ...line?.text.trim() ? [line] : []].slice(-3), last = recent.at(-1);
        inner.control = { element: node, kind, before: { text: last?.text ?? '', near: recent.map(one => one.text.slice(-300)).join('\n'), isTyped: !!last?.fields.length }, fields: at.fields, style, place, top: at.top + place.top, view: at.view, isFaint: inner.isFaint || inner.isInert, isInert: inner.isInert, region: inner.region, isInScroller: at.isInScroller, outer: at.control };
        found.push(inner.control);
      }
      if (tag === 'select' || tag === 'textarea') return;
      // The words in a rich-text field are its contents: lines of their own, that can be left out.
      if (kind === 'field') inner.fields = [...at.fields, node];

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
      && [...inputLabels(control.element) ?? []].some(label => { const place = box(label); return place.width > 1 && place.height > 1 && getComputedStyle(label).visibility === 'visible'; });

    const body = bodyOf(document);
    if (body) visit(body, { view: window, top: 0, depth: 0, region: 'page', style: null, isFaint: false, isInert: false, isPinned: false, isInScroller: false, control: null, isShortCell: false, fields: [] });
    endLine();

    // MARK: Which fields are secret, before anything is said about the page

    const isButton = element => localName(element) === 'input' && BUTTONS.has(inputType(element));
    /** What the page itself calls it: its label, the words on it, its title or its hint. Not what is typed in it, which some pages repeat there. */
    const ownName = control => {
      const { element, kind } = control, typed = isFilledIn(control) ? contentOf(element) : '';
      return [labelled(element), wordsOn(element, kind), squash(attribute(element, 'title')), squash(attribute(element, 'placeholder'))].find(one => one && one !== typed) ?? '';
    };
    /** That, or the closest words the page offers. Not cleaned yet. */
    const nameOf = control => {
      const { element, before } = control, type = localName(element) === 'input' ? inputType(element) : '', parent = up(element);
      const isBox = type === 'checkbox' || type === 'radio';
      return ownName(control) || (isBox && isElement(parent) && findIn(parent, 'input').length === 1 ? wordsIn(parent) : '')
        || (before.isTyped ? '' : clean(before.text, Infinity).slice(-80)) || squash(attribute(element, 'name'));
    };
    /**
     * Whether the page says itself what a typed field holds. If it does not, the reading says only whether the field is
     * filled in: holding back a harmless value is a small fault, showing a secret is not.
     */
    const PURPOSE = /(?:^| )(?:name|given-name|additional-name|family-name|nickname|username|email|organization|organization-title|street-address|address-line[123]|address-level[1-4]|country|country-name|postal-code|bday|sex|tel|tel-[a-z-]+|url|language)$/;
    const saysWhatItIs = control => ownName(control) !== '' || ['email', 'url', 'search'].includes(attribute(control.element, 'type'))
      || PURPOSE.test(squash(attribute(control.element, 'autocomplete')).toLowerCase());
    const doubtfulWords = control => isDoubtful([nameOf(control), attribute(control.element, 'name'), attribute(control.element, 'id')].map(plain).join('\n'));
    const isTrusted = (control, text) => {
      const name = ownName(control), before = control.before.near.split('\n').map(plain).join('\n');
      if (!saysWhatItIs(control) || doubtfulWords(control)) return false;
      // "123456" and "••••" say nothing, and nobody reads to the end of a very long label.
      if (name && (!/\p{L}{2}|\p{Script=Han}/u.test(name) || name.length > 300)) return false;
      const wanted = SECRET_WORDS.filter(([, pattern]) => pattern.test(asked(before))).map(([kind]) => kind);
      if (isDoubtful(before)) wanted.push('code');
      if (!wanted.length) return true;
      // "Enter here" after "We sent you a code": a hint inside the field is no label, and a label may say no more.
      if (!labelled(control.element)) return false;
      // A form that asks for a card goes on to ask for other things, and what is typed of a card is known by its digits.
      if (!takesText(control.element) || wanted.every(kind => kind === 'card')) return true;
      return HARMLESS.test(plain(name)) || /phone|mobile|street|address|house|apartment|quantity|\bqty\b|amount|year|birth/.test(plain(name))
        || !looksLikeSecret(text, 4);
    };
    /** The words the person sees on it; none for a field, whose words are its contents. */
    const wordsOn = (element, kind) => isButton(element)
      ? squash(inputValue(element)) || squash(attribute(element, 'alt')) || { submit: 'Submit', reset: 'Reset' }[inputType(element)] || ''
      : ['input', 'select'].includes(localName(element)) || kind === 'field' || kind === 'slider' ? '' : wordsIn(element);
    const isFilledIn = ({ element, kind }) => kind === 'field' || takesText(element);
    for (const control of found) if (localName(control.element) === 'select' || isFilledIn(control)) judge(control.element, nameOf(control));
    noteSecrets(roots);
    const heldBack = new Set(found.filter(control => state.secrets.has(control.element) || (isFilledIn(control) && !isTrusted(control, contentOf(control.element)))).map(one => one.element));
    const filledIn = found.filter(isFilledIn), known = new Map();
    for (const { element } of filledIn) {
      const kind = state.secrets.get(element), text = contentOf(element);
      if (kind) { remember(element, kind, text); note(kind, text); }
    }
    for (const { element } of filledIn) known.set(element, state.secrets.get(element) ?? copied(contentOf(element)));
    // A "Code" or a field with no name may not be a secret, but if it is, its copies are too.
    for (const control of filledIn) {
      const { element } = control, text = contentOf(element);
      if (!known.get(element) && heldBack.has(element) && (doubtfulWords(control) || (takesText(element) && looksLikeSecret(text, 6)))) note('code', text);
    }
    const isTypedInHeldBack = one => one.fields.some(field => heldBack.has(field));
    lines = lines.filter(one => !isTypedInHeldBack(one));
    // For what is done on the page afterwards.
    state.heldBack = new WeakSet(heldBack);
    state.inDoubt = new WeakSet(found.filter(control => isFilledIn(control) && !isTrusted(control, '0000')).map(one => one.element));
    state.roots = roots;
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

    // MARK: What to report

    const visible = found.filter(control => !control.isInert && !isTypedInHeldBack(control)).filter(control => (!control.isFaint && control.style.visibility === 'visible' && isShown(control)) || hasShownLabel(control));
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
      const letters = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
      // The label a page gives its scripts and the words the person sees can disagree.
      if (label && words && letters(label) !== letters(words)) report.shownAs = clean(words, 160);

      const choices = tag === 'select' ? [...selectOptions(element)] : [];
      if (tag === 'select' || kind === 'field' || (kind === 'menu' && tag === 'input')) {
        const text = contentOf(element), secret = known.has(element) ? known.get(element) : state.secrets.get(element) ?? copied(text);
        report.isFilled = text !== '';
        if (secret) report.secret = secret;
        else if (text && !heldBack.has(element)) report.value = clean(text, 200);
        if (hint && hint !== name && !text) report.hint = clean(hint, 80);
        if (type && !['text', 'password'].includes(type)) report.type = type;
      }
      if (tag === 'select') {
        const open = choices.filter(one => !one.disabled && squash(one.label));
        report.choices = open.slice(0, 30).map(one => clean(one.label, 60)).filter(one => (room -= one.length) > 0);
        report.choiceCount = open.length;
      }
      if (['checkbox', 'radio', 'switch'].includes(kind)) report.isOn = tag === 'input' ? inputChecked(element) : flag(element, 'aria-checked') ?? false;
      else report.isOn = flag(element, 'aria-pressed') ?? flag(element, 'aria-selected');
      if (kind === 'file') report.isFilled = inputFiles(element)?.length > 0;
      report.isOpen = tag === 'summary' ? has(up(element), 'open') : flag(element, 'aria-expanded');
      if (matches(element, ':disabled') || flag(element, 'aria-disabled')) report.isDisabled = true;
      if (matches(element, ':required') || flag(element, 'aria-required')) report.isRequired = true;
      if (flag(element, 'aria-invalid')) report.isInvalid = true;
      if (tag === 'a' && has(element, 'href')) {
        try { const to = new URL(linkAddress(element)); if (!/^https?:$/.test(to.protocol)) report.leadsTo = to.protocol.slice(0, 40); else if (to.hostname !== location.hostname) report.leadsTo = clean(endOf(to.hostname), 120); } catch {}
      }
      return report;
    };
    let number = first;
    const controls = chosen.map(control => {
      state.controls.set(number, new WeakRef(control.element));
      const report = { number: number++, kind: control.kind, name: '' };
      try { Object.assign(report, describe(control)); } catch {}
      return report;
    });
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
    text = text.flatMap(one => (clean(one.text, Infinity).match(/.{1,1000}(?:\s|$)|.{1,1000}/gu) ?? []).map(piece => ({ text: piece.trim(), top: one.top, isPinned: one.isPinned })));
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
      let rest = length(text.slice(start));
      while (start > 0 && rest + text[start - 1].text.length + 1 <= maxText) rest += text[--start].text.length + 1;
    }
    let end = start, used = 0;
    while (end < text.length && used + text[end].text.length <= maxText) used += text[end++].text.length + 1;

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
