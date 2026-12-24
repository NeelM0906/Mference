/// The page reader's script (`BrowserPageReader`), after `BrowserCommonScript`.
///
/// Arguments: `first` (the number the first control gets), `maxControls`,
/// `maxText` (characters). Returns the reading as JSON (`BrowserPageReading`).
enum BrowserReaderScript {
    static let source = BrowserCommonScript.source + "\n" + #"""
    // MARK: Controls

    const ROLES = {
      button: 'button', link: 'link', checkbox: 'checkbox', menuitemcheckbox: 'checkbox', switch: 'switch', radio: 'radio', menuitemradio: 'radio',
      tab: 'tab', menuitem: 'menuItem', option: 'option', treeitem: 'option', combobox: 'menu', listbox: 'menu', textbox: 'field', searchbox: 'field',
      slider: 'slider', spinbutton: 'field',
    };
    const BUTTONS = new Set(['button', 'submit', 'reset', 'image']);
    const roleOf = element => squash(attribute(element, 'role')).toLowerCase().split(' ')[0];
    /** What a control is, or null. 'clickable' is a guess: something the page only styles or scripts as one. */
    const kindOf = (element, style, parentCursor) => {
      const tag = localName(element), role = ROLES[roleOf(element)];
      if (tag === 'input') {
        const type = inputType(element);
        if (type === 'hidden') return null;
        if (BUTTONS.has(type)) return 'button';
        return { checkbox: role === 'switch' ? 'switch' : 'checkbox', radio: 'radio', file: 'file', range: 'slider' }[type] ?? 'field';
      }
      if (tag === 'textarea') return 'field';
      if (tag === 'select') return 'menu';
      if (role) return role;
      if (tag === 'button') return 'button';
      if (tag === 'a' && has(element, 'href')) return 'link';
      if (tag === 'summary') return 'button';
      if (isEditable(element)) return 'field';
      if (tag === 'label' || tag === 'body' || tag === 'html' || tag === 'iframe') return null;
      const focusable = has(element, 'tabindex') && Number(attribute(element, 'tabindex')) >= 0;
      if (has(element, 'onclick') || focusable || (style.cursor === 'pointer' && parentCursor !== 'pointer')) return 'clickable';
      return null;
    };

    // MARK: The walk

    const REGIONS = { main: 'main', dialog: 'dialog', alertdialog: 'dialog', alert: 'notice', status: 'notice', navigation: 'around', banner: 'around', contentinfo: 'around', complementary: 'around' };
    const TAGS = { dialog: 'dialog', main: 'main', article: 'main', nav: 'around', header: 'around', footer: 'around', aside: 'around' };
    /** The part of the page an element belongs to: 'main', a 'dialog', a 'notice', what is 'around' them, or just the 'page'. */
    const regionOf = (element, tag, outer) => {
      const isLive = /^(?:polite|assertive)$/.test(attribute(element, 'aria-live') ?? '');
      let own = attribute(element, 'aria-modal') === 'true' ? 'dialog' : REGIONS[roleOf(element)] ?? (isLive ? 'notice' : TAGS[tag]);
      // Some pages announce their whole list of results this way: that is not a notice.
      if (own === 'notice' && textContent(element).length > 300) own = TAGS[tag];
      if (!own || outer === 'dialog' || outer === 'notice') return outer;
      if ((own === 'around' && outer === 'main') || (tag === 'article' && outer === 'around')) return outer;
      return own;
    };
    const roots = [document], found = [], embedded = new Set(), scrollHeight = get(Element, 'scrollHeight'), clientHeight = get(Element, 'clientHeight');
    let lines = [], line = null, visited = 0, isCut = false;
    const started = performance.now();
    const endLine = () => { if (line && line.text.trim()) lines.push(line); line = null; };
    const addText = (text, top, at) => {
      if (line && (line.region !== at.region || line.field !== at.field)) endLine();
      line ??= { text: '', top, region: at.region, isPinned: at.isPinned, field: at.field };
      line.text += text;
    };
    const isThin = style => parseFloat(style.fontSize) < 4 || /^rgba\(.*, 0(?:\.0\d*)?\)$/.test(style.color);

    const visitText = (node, at) => {
      if (!at.style || at.isFaint || at.style.visibility !== 'visible' || isThin(at.style)) return;
      const text = node.data;
      if (!/\S/.test(text)) { if (line && !line.text.endsWith(' ')) line.text += ' '; return; }
      const range = new Range();
      range.selectNodeContents(node);
      const place = range.getBoundingClientRect();
      if (!place.width || !place.height || place.right + at.view.scrollX <= 0 || (!at.isInScroller && place.bottom + at.view.scrollY <= 0)) return;
      const parts = /^(?:pre|break-spaces)/.test(at.style.whiteSpace) ? text.split('\n') : [text];
      parts.forEach((part, index) => { if (index) endLine(); addText(part.replace(/\s+/g, ' '), place.top + at.top, at); });
    };
    const visit = (node, at) => {
      if (isCut) return;
      if (++visited > 40000 || at.depth > 600 || (visited % 200 === 0 && performance.now() - started > 1500)) { isCut = true; return; }
      if (nodeType(node) === 3) return visitText(node, at);
      if (!isElement(node)) return;
      const tag = localName(node);
      if (tag === 'br') return endLine();
      if (SILENT.has(tag) && tag !== 'select' && tag !== 'textarea') return;
      const style = at.view.getComputedStyle(node);
      if (style.display === 'none') return;
      const place = box(node);
      const isClipped = style.display !== 'inline' && style.display !== 'contents' && style.overflowX !== 'visible' && (place.width <= 1 || place.height <= 1);
      // A part that scrolls by itself: what is above its top is still on the page, and moves although the part does not.
      const isScroller = /^(?:auto|scroll)$/.test(style.overflowY) && scrollHeight(node) > clientHeight(node) + 1;
      const inner = {
        ...at, style, depth: at.depth + 1, region: regionOf(node, tag, at.region),
        isFaint: at.isFaint || parseFloat(style.opacity) < 0.1 || isClipped, isInert: at.isInert || has(node, 'inert'),
        isPinned: !isScroller && (at.isPinned || style.position === 'fixed' || style.position === 'sticky'), isInScroller: at.isInScroller || isScroller,
      };
      if (tag === 'iframe') {
        if (inner.isFaint || style.visibility !== 'visible' || place.width < 40 || place.height < 20) return;
        const page = frameDocument(node), body = page && bodyOf(page);
        if (body) {
          endLine();
          roots.push(page);
          visit(body, { ...inner, top: at.top + place.top, view: viewOf(page), style: null, control: null, isInScroller: false });
          return endLine();
        }
        let host = ''; try { host = new URL(frameAddress(node)).hostname; } catch {}
        if (embedded.size < 5) embedded.add(host || 'an unknown site');
        return;
      }
      const shadow = shadowRoot(node);
      if (shadow) roots.push(shadow);

      const kind = inner.isInert ? null : kindOf(node, style, at.style?.cursor);
      if (kind && !(kind === 'clickable' && (at.control || textContent(node).length > 300))) {
        const last = line?.text.trim() ? line : lines.at(-1)?.region === inner.region ? lines.at(-1) : null;
        inner.control = { element: node, kind, before: { text: last?.text ?? '', field: last?.field }, style, place, top: at.top + place.top, view: at.view, isFaint: inner.isFaint, region: inner.region, isInScroller: at.isInScroller, outer: at.control };
        found.push(inner.control);
      }
      if (tag === 'select' || tag === 'textarea') return;
      // The words in a rich-text field are its contents: lines of their own, that can be left out.
      if (kind === 'field') inner.field = node;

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
    if (body) visit(body, { view: window, top: 0, depth: 0, region: 'page', style: null, isFaint: false, isInert: false, isPinned: false, isInScroller: false, control: null, isShortCell: false });
    endLine();

    // MARK: Which fields are secret, before anything is said about the page

    const isButton = element => localName(element) === 'input' && BUTTONS.has(inputType(element));
    /** What the page itself calls it: its label, the words on it, its title or its hint. */
    const ownName = ({ element, kind }) => labelled(element) || wordsOn(element, kind) || squash(attribute(element, 'title')) || squash(attribute(element, 'placeholder'));
    /** That, or the closest words the page offers. Not cleaned yet. */
    const nameOf = control => {
      const { element, before } = control, type = localName(element) === 'input' ? inputType(element) : '', parent = up(element);
      const isBox = type === 'checkbox' || type === 'radio';
      return ownName(control) || (isBox && isElement(parent) && findIn(parent, 'input').length === 1 ? wordsIn(parent) : '')
        || (state.secrets.has(before.field) ? '' : clean(before.text, Infinity).slice(-80)) || squash(attribute(element, 'name'));
    };
    /**
     * Whether the page says itself what a typed field holds. If it does not, the reading says only whether the field is
     * filled in: holding back a harmless value is a small fault, showing a secret is not.
     */
    const saysWhatItIs = control => ownName(control) !== '' || ['email', 'tel', 'url', 'search'].includes(attribute(control.element, 'type'))
      || !/^(?:|on|off)$/i.test(squash(attribute(control.element, 'autocomplete')));
    /** The words the person sees on it; none for a field, whose words are its contents. */
    const wordsOn = (element, kind) => isButton(element)
      ? squash(inputValue(element)) || squash(attribute(element, 'alt')) || { submit: 'Submit', reset: 'Reset' }[inputType(element)] || ''
      : ['input', 'select'].includes(localName(element)) || kind === 'field' || kind === 'slider' ? '' : wordsIn(element);
    const isFilledIn = ({ element, kind }) => kind === 'field' || takesText(element);
    for (const control of found) if (localName(control.element) === 'select' || isFilledIn(control)) judge(control.element, nameOf(control));
    noteSecrets(roots);
    const heldBack = new Set(found.filter(({ element, kind }) => state.secrets.has(element) || (isFilledIn({ element, kind }) && !saysWhatItIs({ element, kind }))).map(one => one.element));
    lines = lines.filter(one => !heldBack.has(one.field));
    // For what is done on the page afterwards.
    state.heldBack = new WeakSet(heldBack);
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

    // MARK: What to report

    const visible = found.filter(control => (!control.isFaint && control.style.visibility === 'visible' && isShown(control)) || hasShownLabel(control));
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
    const describe = control => {
      const { element, kind } = control, tag = localName(element), type = tag === 'input' ? inputType(element) : '';
      const label = labelled(element), words = wordsOn(element, kind), hint = squash(attribute(element, 'placeholder')), name = nameOf(control);
      const report = { kind, name: clean(name, 160) };
      const letters = text => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, '');
      // The label a page gives its scripts and the words the person sees can disagree.
      if (label && words && !letters(label).includes(letters(words)) && !letters(words).includes(letters(label))) report.shownAs = clean(words, 160);

      const choices = tag === 'select' ? [...selectOptions(element)] : [];
      if (tag === 'select' || kind === 'field' || (kind === 'menu' && tag === 'input')) {
        const text = contentOf(element), secret = state.secrets.get(element) ?? copied(text);
        report.isFilled = text !== '';
        if (secret) report.secret = secret;
        else if (text && !heldBack.has(element)) report.value = clean(text, 200);
        if (hint && hint !== name && !text) report.hint = clean(hint, 80);
        if (type && !['text', 'password'].includes(type)) report.type = type;
      }
      if (tag === 'select') {
        const open = choices.filter(one => !one.disabled && squash(one.label));
        report.choices = open.slice(0, 30).map(one => clean(one.label, 60));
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
        try { const to = new URL(linkAddress(element)); if (!/^https?:$/.test(to.protocol)) report.leadsTo = to.protocol; else if (to.hostname !== location.hostname) report.leadsTo = to.hostname; } catch {}
      }
      return report;
    };
    let number = first;
    const controls = chosen.map(control => {
      state.controls.set(number, new WeakRef(control.element));
      return { number: number++, ...describe(control) };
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
    return JSON.stringify({
      address: /^https?:$/.test(location.protocol) ? clean(location.origin + location.pathname, 300) : location.protocol,
      title: clean(titleOf(document), 200),
      controls, controlCount: shown.length, embedded: [...embedded],
      urgent: cut(urgent, 2000), text: text.slice(start, end).map(one => one.text).join('\n'),
      startsLater: start > 0, endsEarlier: end < text.length, isCut,
      isAtTop: scrollY <= 1, isAtBottom: scrollY + innerHeight >= height - 1,
    // Half an emoji is not text: the app could not read the answer.
    }, (key, value) => typeof value === 'string' ? value.toWellFormed() : value);
    """#
}
