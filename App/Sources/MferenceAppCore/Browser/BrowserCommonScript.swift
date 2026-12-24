/// What Mference's page scripts share: a document as it is, whatever the page
/// did to its own copy of the built-ins, what must never leave the page, and
/// what a control is called. Goes in front of each script's own source and
/// runs in Mference's script world (`BrowserScript.world`).
enum BrowserCommonScript {
    static let source = #"""
    // Kept per document. A symbol, because a page can name an element after any string.
    const KEY = Symbol.for('mference.browser');
    const state = globalThis[KEY] ??= { controls: new Map(), secrets: new WeakMap(), heldBack: new WeakSet(), roots: [document] };

    // A form field named "parentNode" or an image named "body" would answer in place of the
    // real property. The prototypes' own accessors cannot be replaced that way.
    const get = (type, key) => { const own = Object.getOwnPropertyDescriptor(type.prototype, key).get; return node => own.call(node); };
    const call = (type, key) => { const own = type.prototype[key]; return (node, ...values) => own.apply(node, values); };
    const nodeType = get(Node, 'nodeType'), parentNode = get(Node, 'parentNode'), childNodes = get(Node, 'childNodes');
    const textContent = get(Node, 'textContent');
    const contains = call(Node, 'contains'), rootOf = call(Node, 'getRootNode');
    const localName = get(Element, 'localName'), shadowRoot = get(Element, 'shadowRoot');
    const attribute = call(Element, 'getAttribute'), has = call(Element, 'hasAttribute'), matches = call(Element, 'matches');
    const box = call(Element, 'getBoundingClientRect'), closest = call(Element, 'closest'), findIn = call(Element, 'querySelectorAll');
    const bodyOf = get(Document, 'body'), titleOf = get(Document, 'title'), viewOf = get(Document, 'defaultView');
    const scroller = get(Document, 'scrollingElement'), findInDocument = call(Document, 'querySelectorAll'), findInShadow = call(DocumentFragment, 'querySelectorAll');
    const frameDocument = get(HTMLIFrameElement, 'contentDocument'), frameAddress = get(HTMLIFrameElement, 'src');
    const inputType = get(HTMLInputElement, 'type'), inputValue = get(HTMLInputElement, 'value');
    const inputChecked = get(HTMLInputElement, 'checked'), inputLabels = get(HTMLInputElement, 'labels');
    const inputFiles = get(HTMLInputElement, 'files');
    const areaValue = get(HTMLTextAreaElement, 'value'), areaLabels = get(HTMLTextAreaElement, 'labels');
    const selectOptions = get(HTMLSelectElement, 'options'), selectLabels = get(HTMLSelectElement, 'labels');
    const linkAddress = get(HTMLAnchorElement, 'href'), assigned = call(HTMLSlotElement, 'assignedNodes');

    /** One line, without characters nobody sees: "4242\u200B4242" must not pass for something else than 42424242. */
    const squash = text => String(text ?? '').replace(/\p{Default_Ignorable_Code_Point}/gu, '').replace(/\s+/g, ' ').trim();
    /** At most `limit` long, never cut through the middle of an emoji. */
    const cut = (text, limit) => text.length > limit ? text.slice(0, limit).replace(/[\uD800-\uDBFF]$/, '').trimEnd() + '…' : text;
    const isElement = node => !!node && nodeType(node) === 1;
    const up = node => { const parent = parentNode(node); return parent && nodeType(parent) === 11 ? (parent.host ?? null) : parent; };
    const children = node => {
      if (nodeType(node) === 1) {
        const shadow = shadowRoot(node);
        if (shadow) return childNodes(shadow);
        if (localName(node) === 'slot') { const given = assigned(node); if (given.length) return given; }
      }
      return childNodes(node);
    };

    // MARK: Secret fields

    /** What a field's words ask for. Each pattern sees one label or attribute per line, in lower case. */
    const SECRET_WORDS = [
      ['card', /\bcc ?(?:num|number|no|exp|csc|cvc|cvv|name|month|year)|card ?(?:num|number|no\b|holder|code)|name on card|\bcvv ?2?\b|\bcvc ?2?\b|\bcsc\b|(?:credit|debit) ?card|\bexpir|\bexp (?:date|month|year)|security code|kartennummer|num[ée]ro de (?:la )?(?:carte|tarjeta)/],
      ['code', /one[ -]?time|\bt?otp\b|\b2 ?fa\b|\bmfa\b|two[ -]?factor|(?:verification|verify|authentication|authenticator|sms|login|recovery|backup|access) code|(?:\d|four|five|six|eight) digit (?:(?!zip|post|area)\w+ )?code|\bcode\b.*(?:sent|texted|emailed|authenticator)|(?:sent|texted|emailed).*\bcode\b/],
      ['password', /passw|passcode|passphrase|\bpwd\b|\bpin\b|^pass$|kennwort|contrase|mot de passe|\bsenha\b|wachtwoord|salasana|hasło|lösenord|adgangskode|пароль|密码|密碼|パスワード|暗証|비밀번호/m],
      ['identity', /social security|\bssn\b|\bpassport (?:no|num|number|id)\b|^(?:your |enter your )?passport$|national (?:id|insurance|identity)|identity (?:card|number)|\bid (?:card|number)\b|licen[cs]e (?:no|num|number|id)\b|^(?:your )?(?:driver'?s?|driving) licen[cs]e$|tax(?:payer)? (?:id|number)|\bitin\b|government id|aadhaar|personnummer/m],
    ];
    const kindBy = words => SECRET_WORDS.find(([, pattern]) => pattern.test(words))?.[0] ?? null;
    /** "cardNumber", "card_number" and "Card number:" are the same words. Cut, as a page can write any length. */
    const plain = words => squash(words).slice(0, 200).replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Za-z]{3})(\d)/g, '$1 $2').replace(/[_\-.:*()\[\]]+/g, ' ')
      .replace(/ +/g, ' ').trim().toLowerCase();

    /**
     * 'password', 'code', 'card', 'identity' or null. Judged once per field, by the name it is reported with, and kept:
     * the reading and everything done later on the page go by the same answer, also after "Show password".
     */
    const judge = (field, name) => {
      if (state.secrets.has(field)) return state.secrets.get(field);
      const kind = kindOfSecret(field, name);
      if (kind) state.secrets.set(field, kind);
      return kind;
    };
    const kindOfSecret = (field, name) => {
      const tag = localName(field), type = tag === 'input' ? inputType(field) : '';
      if (type === 'password') return 'password';
      const purpose = squash(attribute(field, 'autocomplete')).toLowerCase();
      if (/\bcc-/.test(purpose)) return 'card';
      if (/\bone-time-code\b/.test(purpose)) return 'code';
      if (/\b(?:current|new)-password\b/.test(purpose)) return 'password';
      const words = [name, ...['name', 'id', 'aria-label', 'placeholder', 'title'].map(key => attribute(field, key))].map(plain).join('\n');
      const own = kindBy(words);
      if (own) return own;
      // What a page shows as dots is not for others to read.
      if (!['none', '', undefined].includes(getComputedStyle(field).webkitTextSecurity)) return 'password';
      // One number over several boxes: the heading says what it is ("Social Security number"), the box only "First three digits".
      const length = Number(attribute(field, 'maxlength') ?? 0);
      if ((length < 1 || length > 4) && !/\bdigits?\b/.test(words)) return null;
      const group = closest(field, 'fieldset, [role="group"]'), legend = group && findIn(group, 'legend')[0];
      const heading = group ? kindBy(plain(attribute(group, 'aria-label') ?? (legend ? wordsIn(legend) : ''))) : null;
      if (heading) return heading;
      for (let near = up(field), i = 0; length === 1 && isElement(near) && i < 3; near = up(near), i++) {
        if (findIn(near, 'input[maxlength="1"]').length >= 4) return 'code';
      }
      return null;
    };

    // MARK: What was typed in them, wherever the page shows it

    const TYPED = new Set(['text', 'password', 'tel', 'number', 'email', 'search', 'url']);
    const isEditable = element => has(element, 'contenteditable') && attribute(element, 'contenteditable').toLowerCase() !== 'false';
    const takesText = field => { const tag = localName(field); return tag === 'input' ? TYPED.has(inputType(field)) : tag === 'textarea' || isEditable(field); };
    const selected = menu => [...selectOptions(menu)].find(one => one.selected);
    /** What a field holds now, as the person sees it. */
    const contentOf = field => {
      const tag = localName(field);
      return squash(tag === 'input' ? inputValue(field) : tag === 'textarea' ? areaValue(field) : tag === 'select' ? selected(field)?.label : wordsIn(field));
    };

    /** Digits of the card numbers typed on the page, and every other secret with the pattern that finds it. */
    const cards = new Set(), copies = new Map();
    /** Notes what is typed in every secret field under `roots`, shown or not: pages keep hidden twins of a password field. */
    const noteSecrets = roots => {
      for (const root of roots) {
        for (const field of (nodeType(root) === 9 ? findInDocument : findInShadow)(root, 'input, textarea, [contenteditable]')) {
          const kind = takesText(field) ? judge(field, labelled(field)) : null, value = kind ? contentOf(field) : '', digits = value.replace(/\D/g, '');
          if (kind === 'card' && digits.length > 12) { cards.add(digits); continue; }
          // The name on a card is a name like any other.
          if (value.length < 3 || (kind === 'card' && digits.length < 3)) continue;
          // As words of their own: a CVC of 737 is not in "7370", but is in "CVC737".
          const edge = /\p{L}/u.test(value) ? '[\\p{L}\\p{N}]' : '\\d', exact = value.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&');
          copies.set(value, { kind, pattern: new RegExp(value.length < 6 ? `(?<!${edge})${exact}(?!${edge})` : exact, 'gu') });
        }
      }
    };
    const isCardNumber = digits => {
      if (!/^(?:[3-6]|2[2-7]|8[12])\d{12,18}$/.test(digits)) return false;
      let sum = 0;
      for (let i = 0; i < digits.length; i++) {
        let digit = +digits[digits.length - 1 - i];
        if (i % 2 && (digit *= 2) > 9) digit -= 9;
        sum += digit;
      }
      return sum % 10 === 0;
    };
    /** `text` without card numbers, also when other digits follow one ("4242 4242 4242 4242 12/34"). */
    const withoutCards = text => text.replace(/\d+(?:[ -]\d+)*/g, run => {
      if (run.length < 13) return run;
      const parts = run.split(/([ -])/);
      for (let i = 0; i < parts.length; i += 2) {
        let digits = '';
        for (let j = i; j < parts.length && digits.length < 19; j += 2) {
          digits += parts[j];
          if (isCardNumber(digits)) return withoutCards(parts.slice(0, i).join('')) + '[hidden]' + withoutCards(parts.slice(j + 1).join(''));
        }
      }
      return run;
    });
    /**
     * Whether what is typed in a field holds a card number, however it is written: "4242.4242…", "4242/4242…", wide digits.
     * Stricter than for page text, where dates and prices stand side by side.
     */
    const holdsCard = text => { const digits = squash(String(text).normalize('NFKC')).replace(/(?<=\d)[^\p{L}\p{N}]+(?=\d)/gu, ' '); return withoutCards(digits) !== digits; };
    /** The kind of secret `text` holds a copy of, or null. */
    const copied = text => holdsCard(text) ? 'card' : [...copies.values()].find(one => { one.pattern.lastIndex = 0; return one.pattern.test(text); })?.kind ?? null;
    /** `text` without any copy of a secret. Whole card numbers first, then their parts, then the longest of the rest. */
    const withoutSecrets = text => {
      text = withoutCards(text);
      if (cards.size) text = text.replace(/\d{4,}/g, part => [...cards].some(one => one.includes(part)) ? '[hidden]' : part);
      for (const [, { pattern }] of [...copies].sort((a, b) => b[0].length - a[0].length)) text = text.replace(pattern, '[hidden]');
      return text;
    };
    /** One line of page text that may leave the page. */
    const clean = (text, limit) => cut(withoutSecrets(squash(text)), limit);

    // MARK: Names

    const SILENT = new Set(['script', 'style', 'noscript', 'template', 'head', 'select', 'datalist', 'textarea', 'canvas', 'video', 'audio', 'object', 'embed']);
    /** The words inside an element, pictures' descriptions included. */
    const wordsIn = (element, except, limit = 400) => {
      const parts = [];
      let length = 0;
      const visit = (node, depth) => {
        if (length > limit || depth > 200 || node === except) return;
        if (nodeType(node) === 3) { const text = squash(node.data); if (text) { parts.push(text); length += text.length; } return; }
        if (!isElement(node)) return;
        const tag = localName(node);
        // What is typed in a secret rich-text field is no part of what stands around it.
        if (SILENT.has(tag) || (node !== element && isEditable(node) && state.secrets.has(node))) return;
        if (node !== element && getComputedStyle(node).display === 'none') return;
        const said = tag === 'img' ? attribute(node, 'alt') : tag === 'svg' ? attribute(node, 'aria-label') : null;
        if (said) { parts.push(said); length += said.length; }
        for (const child of children(node)) visit(child, depth + 1);
      };
      visit(element, 0);
      return squash(parts.join(' '));
    };
    const labelled = element => {
      const ids = squash(attribute(element, 'aria-labelledby'));
      if (ids) {
        const root = rootOf(element);
        const find = nodeType(root) === 9 ? Document.prototype.getElementById : DocumentFragment.prototype.getElementById;
        const said = squash(ids.split(' ').slice(0, 8).map(id => { try { const at = find.call(root, id); return at ? wordsIn(at, element) : ''; } catch { return ''; } }).join(' '));
        if (said) return said;
      }
      const label = squash(attribute(element, 'aria-label'));
      if (label) return label;
      const tag = localName(element);
      const labels = tag === 'input' ? inputLabels(element) : tag === 'textarea' ? areaLabels(element) : tag === 'select' ? selectLabels(element) : null;
      return squash([...labels ?? []].map(one => wordsIn(one, element)).join(' '));
    };
    """#
}
