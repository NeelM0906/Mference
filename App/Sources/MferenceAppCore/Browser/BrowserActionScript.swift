/// Presses, fills in, and chooses inside a page (`BrowserPageActions`),
/// after `BrowserCommonScript`.
///
/// Everything here is an event on the page's own document. Nothing becomes an
/// event of the app, so no letter can reach one of Mference's own shortcuts.
///
/// Arguments: `action`, `number`, `text`, `check` (`BrowserPageActions.Check`),
/// `permit`, null for none, and `until`. Returns the outcome as JSON
/// (`BrowserActionOutcome`).
enum BrowserActionScript {
    static let source = BrowserCommonScript.source + "\n" + BrowserFormScript.functions + "\n" + #"""
    const set = (type, key) => { const own = Object.getOwnPropertyDescriptor(type.prototype, key).set; return (node, value) => own.call(node, value); };
    const setInput = set(HTMLInputElement, 'value'), setArea = set(HTMLTextAreaElement, 'value'), setChosen = set(HTMLOptionElement, 'selected');
    const dispatch = call(EventTarget, 'dispatchEvent');
    const focus = call(HTMLElement, 'focus'), visible = call(Element, 'checkVisibility'), show = call(Element, 'scrollIntoView'), piecesOf = call(Element, 'getClientRects'), slotOf = get(Element, 'assignedSlot');
    const answer = (result, more) => JSON.stringify({ result, ...more }, (key, value) => typeof value === 'string' ? value.toWellFormed() : value);

    // The page may have been busy for a while: is it still Mference's? This asks and waits in one breath, so from here to
    // the end of the press neither the page nor the person can come between.
    if (permit !== null && window.prompt(permit) !== '1') return answer('withdrawn');
    // The page was busy for so long that the call has failed already: a second try would press twice.
    if (Date.now() > until) return answer('late');
    const element = state.controls.get(number)?.deref();
    if (!element || !isConnected(element)) return answer('gone');
    /** Where a control shows, or null. "display: contents" has no box of its own, its content has. */
    const shownAt = (at, depth = 0) => {
      const place = box(at);
      if (place.width > 1 && place.height > 1) return visible(at, { visibilityProperty: true, opacityProperty: true }) ? place : null;
      if (depth < 3) for (const child of children(at)) { const inside = isElement(child) && shownAt(child, depth + 1); if (inside) return inside; }
      return null;
    };
    const tag = localName(element), type = tag === 'input' ? inputType(element) : '', page = documentOf(element), view = viewOf(page) ?? window;
    if (matches(element, ':disabled') || attribute(element, 'aria-disabled') === 'true') return answer('disabled');
    noteTyped(state.roots.filter(root => nodeType(root) === 9 || isConnected(root.host)));

    const fireAt = (target, Type, name, options) => dispatch(target, new Type(name, { bubbles: true, cancelable: true, composed: true, view: Type === Event ? undefined : view, ...options }));
    const fire = (Type, name, options) => fireAt(element, Type, name, options);
    /** What stands around it as the page is drawn: words that fill a slot stand in the slot. */
    const around = at => slotOf(at) ?? up(at);
    /** What a pointer would meet there, in open shadow trees too. */
    const metAt = (whole, x, y) => {
      let met = Document.prototype.elementFromPoint.call(whole, x, y);
      while (isElement(met) && shadowRoot(met)) {
        const inside = ShadowRoot.prototype.elementFromPoint.call(shadowRoot(met), x, y);
        if (!isElement(inside) || inside === met || rootOf(inside) !== shadowRoot(met)) break;
        met = inside;
      }
      return met;
    };
    const isWithin = (outer, at) => { for (; isElement(at); at = around(at)) if (at === outer) return true; return false; };
    /**
     * Whether a layer lies between a person and `target` at that place: a dialog, or something lifted off the page that is
     * at least half as wide and as high as the window. What a page draws over its own field ("Where to?") is no layer.
     */
    const isUnderLayer = (target, met) => {
      const whole = viewOf(documentOf(target)) ?? window;
      for (let at = met; isElement(at) && !isWithin(at, target); at = around(at)) {
        if (matches(at, 'dialog:modal')) return true;
        const place = box(at);
        // A frame can be as low as one field.
        if (place.width >= whole.innerWidth / 2 && place.height >= Math.max(whole.innerHeight / 2, 150) && getComputedStyle(at).position !== 'static') return true;
      }
      return false;
    };
    /** Whether any of `target` is drawn there, under whatever else: WebKit knows what a box clips away and what hangs out of it. */
    const isDrawnAt = (target, x, y) => {
      if (getComputedStyle(target).pointerEvents === 'none') return true;
      const root = rootOf(target), whole = Document.prototype.elementsFromPoint.call(documentOf(target), x, y);
      return [...whole, ...nodeType(root) === 11 ? ShadowRoot.prototype.elementsFromPoint.call(root, x, y) : []].some(one => isWithin(target, one));
    };
    /** Whether a person could reach `target` there, through the frames around it too. */
    const isOpen = (target, x, y) => {
      for (;;) {
        const met = metAt(documentOf(target), x, y);
        if (!met || !isDrawnAt(target, x, y) || (!isWithin(target, met) && !isWithin(met, target) && isUnderLayer(target, met))) return false;
        for (let at = target; isElement(at); at = around(at)) if (has(at, 'inert')) return false;
        const inner = viewOf(documentOf(target)), frame = inner && inner !== inner.parent ? inner.frameElement : null;
        if (!inner || inner === inner.parent) return true;
        if (!frame) return false;
        const place = box(frame), style = getComputedStyle(frame), scale = place.width / (frame.offsetWidth || place.width || 1);
        x = place.x + (x + frame.clientLeft + parseFloat(style.paddingLeft)) * scale; y = place.y + (y + frame.clientTop + parseFloat(style.paddingTop)) * scale;
        target = frame;
      }
    };
    /** A place where a person could press `target`, or null. A link over two lines has two boxes, and nothing in the middle of both. */
    const placeOn = target => {
      const whole = shownAt(target);
      for (const one of whole ? [whole, ...[...piecesOf(target)].slice(0, 8)] : []) {
        if (one.width <= 1 || one.height <= 1) continue;
        for (const [across, down] of [[0.5, 0.5], [0.2, 0.3], [0.8, 0.3], [0.2, 0.7], [0.8, 0.7]]) {
          const x = one.x + one.width * across, y = one.y + one.height * down;
          if (isOpen(target, x, y)) return { x, y };
        }
      }
      return null;
    };

    if (action === 'click') {
      // A box is often hidden behind a drawn one: then its label is what the person sees and presses.
      const isBox = tag === 'input' && /^(?:checkbox|radio)$/.test(type), labels = isBox ? [...inputLabels(element) ?? []] : [];
      const targets = [element, ...labels].filter(one => shownAt(one));
      if (!targets.length) return answer('gone');
      // What was judged, and shown to the person, is what is pressed: nothing of the page runs between this and the first event.
      const isAsRead = () => check === 'none' || state.faces.get(element) === faceOf(element);
      const send = sendOf(element);
      if (!isAsRead() || (check === 'send' && state.sends.get(number) !== textOf(send))) return answer('changed');
      // A form that is not complete is not sent, and the page says so in a way only the person sees.
      const missing = send.isSubmit && !skipsChecks(send.form) && !has(element, 'formnovalidate') ? [...formElements(send.form)].find(one => localName(one) !== 'fieldset' && matches(one, ':invalid')) : null;
      const pressed = () => answer('done', missing ? { missing: clean(labelled(missing) || attribute(missing, 'placeholder') || attribute(missing, 'name') || 'A field', 120) } : {});
      let place = null;
      for (const target of targets) {
        show(target, { block: 'center', inline: 'center', behavior: 'instant' });
        if (place = placeOn(target)) break;
      }
      if (!place) return answer('covered');
      // What was numbered is pressed, whatever else is drawn in it: never the "Delete" in the middle of a card.
      // Only a tab, a menu item or a drawn box does nothing itself when the one link or box in it does the work.
      const isItem = !matches(element, 'a[href], button, input, select, textarea, summary'), itemRole = /^(?:tab|menuitem|menuitemradio|menuitemcheckbox|option|treeitem|row|listitem)$/;
      const inside = isItem ? [...findIn(element, 'a[href], button, input, select, textarea')].filter(one => {
        for (let at = up(one); at && at !== element; at = up(at)) if (itemRole.test(attribute(at, 'role') ?? '')) return false;
        return true;
      }) : [];
      // With words of its own it does something itself: a row that opens has a box to tick it. And the link must carry its name.
      const words = wordsIn(element), names = link => { const said = wordsIn(link); return !!shownAt(link) && getComputedStyle(link).pointerEvents !== 'none' && said && words.startsWith(said) && said.length * 2 >= words.length; };
      const boxes = inside.filter(one => localName(one) === 'input' && /^(?:checkbox|radio)$/.test(inputType(one))), links = inside.filter(one => localName(one) === 'a');
      const works = boxes.length === 1 && inside.length === 1 && !words && !attribute(element, 'role') ? boxes[0] : links.length === 1 && names(links[0]) && itemRole.test(attribute(element, 'role') ?? '') ? links[0] : element;
      if (matches(works, ':disabled') || (works === element && localName(works) === 'a' && getComputedStyle(works).pointerEvents === 'none')) return answer('disabled');
      const at = { clientX: place.x, clientY: place.y, button: 0 }, pointer = { ...at, pointerId: 1, pointerType: 'mouse', isPrimary: true };
      const tell = (Type, name, options) => fireAt(works, Type, name, options);
      // The whole sequence: some menus open on the first event, some on the last.
      tell(PointerEvent, 'pointerover', pointer); tell(PointerEvent, 'pointerenter', { ...pointer, bubbles: false });
      tell(MouseEvent, 'mouseover', at); tell(PointerEvent, 'pointermove', pointer); tell(MouseEvent, 'mousemove', at);
      tell(PointerEvent, 'pointerdown', { ...pointer, buttons: 1 });
      if (tell(MouseEvent, 'mousedown', { ...at, buttons: 1, detail: 1 }) && works instanceof view.HTMLElement) focus(works, { preventScroll: true });
      tell(PointerEvent, 'pointerup', pointer); tell(MouseEvent, 'mouseup', { ...at, detail: 1 });
      if (!isConnected(works)) return pressed();
      // The page has heard the first half of the press since.
      if (!isAsRead()) return answer('changed');
      tell(MouseEvent, 'click', { ...at, detail: 1 });
      return pressed();
    }

    if (!shownAt(element)) return answer('gone');
    if (check !== 'none' && state.faces.get(element) !== faceOf(element)) return answer('changed');
    /** Judged when it was read, and again each time: a page can turn any field into a password field. */
    const secretNow = () => kindOfSecret(element, labelled(element)) ?? judge(element, labelled(element));
    // Only the person enters a password, a code, a card or an ID, whatever the text is.
    // A field may be called anything after "We sent you a code": "Enter it here", "6 digits", "Verify your phone". So its own
    // words decide. When all of them are such as these, it does not say what it is for, and the lines before it do.
    const UNSAID = new Set(('enter type put paste please it this that the a an your you we our us have here below code codes number numbers digit digits four five six eight '
      + 'confirmation confirm verification verify validation sent send to from in on by of for is was phone mobile telephone email e mail address text texted message sms app device '
      + 'received receive get got just security access login log sign pin otp field input value required optional').split(' '));
    const own = plain(labelled(element) || attribute(element, 'placeholder') || attribute(element, 'title') || ''), near = (state.near.get(element) ?? '').split('\n').map(plain).join('\n');
    const isUnsaid = own.split(/[^\p{L}\p{N}]+/u).every(word => !word || UNSAID.has(word) || /^\d+$/.test(word));
    // Its own words are among those lines. A voucher or a booking has a code too, and one that stands on the page is no secret.
    const wanted = (own ? near.replaceAll(own, ' ') : near).replace(/\b(?:promo|promotional|discount|coupon|voucher|gift|gift card|offer|referral|invite|invitation|booking|order|tracking|class|course|product|item|store|qr|zip|post|postal|area|country) (?:codes?|numbers?)\b/g, ' ');
    const signs = text.replace(/[^\p{L}\p{N}]+/gu, ''), isOnPage = near.replace(/[^\p{L}\p{N}\n]+/gu, '').includes(signs.toLowerCase());
    // Digits, or signs of one kind, in at most two groups: "884 213", "WDJB-MJHT". Not "12 High St".
    const looksLikeCode = /^[\p{L}\p{N}]+(?:[ -][\p{L}\p{N}]+)?$/u.test(squash(text)) && signs.length >= 4 && signs.length <= 8 && (/\d/.test(signs) || signs === signs.toUpperCase()) && (signs === signs.toUpperCase() || signs === signs.toLowerCase());
    const wantsCode = isUnsaid && looksLikeCode && !isOnPage && /\b(?:codes?|pass ?codes?|pin|digits?|numbers?|texted|sms|sent|sending|authenticator)\b/.test(wanted);
    const refused = secretNow() ?? (holdsCard(text) ? 'card' : wantsCode ? 'code' : null);
    if (refused) return answer('needsPerson', { secret: refused });

    /** From here on the field may tell what it holds, while that is exactly this. A frame listens to its own fields. */
    const claim = words => { for (const one of new Set([state, view[KEY]])) one?.own.set(element, squash(words)); };

    if (action === 'choose' && tag !== 'select') return answer('notAMenu');
    const isField = TYPED.has(type) || ['date', 'time', 'datetime-local', 'month', 'week'].includes(type) || tag === 'textarea';
    // A person could not reach it either.
    show(element, { block: 'center', behavior: 'instant' });
    if (![element, ...labelsOf(element)].some(placeOn)) return answer('covered');
    if (action === 'type') {
      if (!isField && !element.isContentEditable) return answer('notAField');
      if (isField && element.readOnly) return answer('disabled');
    }

    if (action === 'choose') {
      const plain = label => squash(label).toLowerCase(), wanted = plain(text);
      const choices = [...selectOptions(element)].filter(one => !matches(one, ':disabled'));
      // By whole words: "5" is not "25", and "male" not "Female".
      const part = new RegExp('(?<![\\p{L}\\p{N}])' + wanted.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&') + '(?![\\p{L}\\p{N}])', 'u'), close = choices.filter(one => part.test(plain(one.label)));
      const choice = choices.find(one => plain(one.label) === wanted) ?? (wanted && close.length === 1 && ![...selectOptions(element)].some(one => plain(one.label) === wanted) ? close[0] : null);
      const told = choice ? [] : choices.slice(0, 30).map(one => clean(one.label, 60));
      if (!choice) return answer('noSuchChoice', choices.some((one, i) => told[i]?.includes('[hidden]') && numberIn(one.label)) ? {} : { choices: told });
      if (choice.selected) return answer('unchanged', { value: clean(choice.label, 200) });
      focus(element, { preventScroll: true });
      setChosen(choice, true);
      claim(choice.label);
      fire(Event, 'input'); fire(Event, 'change');
      return answer(choice.selected ? 'done' : 'notTaken', { value: clean(choice.label, 200) });
    }

    const read = () => tag === 'input' ? inputValue(element) : tag === 'textarea' ? areaValue(element) : squash(textContent(element));
    const write = value => tag === 'input' ? setInput(element, value) : setArea(element, value);
    // As in a reading: only Mference's own words are told, not what the page or the person made of them.
    const holds = value => value === text && !secretNow() ? cut(text, 200) : undefined;
    const before = read();
    if (before === text) return answer('unchanged');
    const most = isField ? element.maxLength : -1;
    if (most >= 0 && text.length > most) return answer('tooLong', { limit: most });
    if (isField) {
      // A date or number field empties itself when the text is not one.
      write(text);
      const takes = read() !== '';
      write(before);
      if (text && !takes) return answer('wrongFormat', { type });
    }
    focus(element, { preventScroll: true });
    // Old suggestion lists wait for a key, new ones for the input event.
    const key = { key: [...text].at(-1) ?? 'Backspace' };
    fire(KeyboardEvent, 'keydown', key);
    // The page has heard two events since: it may have made another field of this one.
    const became = secretNow();
    if (became) return answer('needsPerson', { secret: became });
    const inserted = { inputType: text ? 'insertText' : 'deleteContentBackward', data: text || null };
    if (isField) {
      // All of it is replaced, and a page that checks the new text works it out from what is selected.
      element.select?.();
      // A page may refuse it, or write it itself.
      if (fire(InputEvent, 'beforeinput', inserted)) {
        write(text);
        claim(text);
        fire(InputEvent, 'input', { ...inserted, cancelable: false });
      } else if (read() === text) claim(text);
    } else {
      // By its ends, which also works in a shadow tree.
      view.getSelection().setBaseAndExtent(element, 0, element, childNodes(element).length);
      claim(text);
      Document.prototype.execCommand.call(page, text ? 'insertText' : 'delete', false, text);
    }
    fire(KeyboardEvent, 'keyup', key);
    if (isField) fire(Event, 'change');
    // A field may shape what it is given ("07700900123" becomes "07700 900123").
    // Many pages answer an event a moment later.
    await new Promise(done => setTimeout(done, 0));
    const after = read();
    return answer(after === before || (text && !after) ? 'notTaken' : 'done', { value: holds(after) });
    """#
}
