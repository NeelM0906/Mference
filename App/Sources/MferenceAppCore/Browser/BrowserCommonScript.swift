/// What Mference's page scripts share: a document as it is, whatever the page
/// did to its own copy of the built-ins, what must never leave the page, and
/// what a control is called. Goes in front of each script's own source and
/// runs in Mference's script world (`BrowserScript.world`).
enum BrowserCommonScript {
    static let source = #"""
    // Kept per document. A symbol, because a page can name an element after any string.
    const KEY = Symbol.for('mference.browser');
    const state = globalThis[KEY] ??= { controls: new Map(), secrets: new WeakSet() };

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

    // MARK: Text that must never leave the page

    const SECRET_WORDS = [
      ['card', /\bcc ?(?:num|number|no|exp|csc|cvc|cvv|name|month|year)|card ?(?:num|number|no\b|holder|code)|name on card|\bcvv2?\b|\bcvc2?\b|\bcsc\b|(?:credit|debit) ?card|\bexpir|\bexp (?:date|month|year)|security code|kartennummer|num[ée]ro de (?:la )?(?:carte|tarjeta)/],
      ['code', /one[ -]?time|\bt?otp\b|\b2 ?fa\b|\bmfa\b|two[ -]?factor|(?:verification|verify|authentication|authenticator|sms|login) code|(?:\d|four|five|six|eight)[ -]?digits?\b(?! (?:zip|post))|\bcode\b.* (?:sent|texted|emailed)\b|(?:sent|texted|emailed) .*\bcode\b/],
      ['password', /passw|passcode|passphrase|\bpwd\b|\bpin\b|(?:^|\n)pass(?:$|\n)|kennwort|contrase|mot de passe|\bsenha\b|wachtwoord|salasana|hasło|lösenord|adgangskode|пароль|密码|密碼|パスワード|暗証|비밀번호/],
      ['identity', /social security|\bssn\b|passport|national (?:id|insurance|identity)|identity (?:card|number)|\bid (?:card|number)\b|driver'?s? ?licen[cs]e|licen[cs]e number|tax(?:payer)? (?:id|number)|\bitin\b|government id|aadhaar|personnummer/],
    ];
    const isCardNumber = digits => {
      let sum = 0;
      for (let i = 0; i < digits.length; i++) {
        let digit = +digits[digits.length - 1 - i];
        if (i % 2 && (digit *= 2) > 9) digit -= 9;
        sum += digit;
      }
      return digits.length >= 13 && digits.length <= 19 && /[1-9]/.test(digits) && sum % 10 === 0;
    };
    /** `text` without card numbers, also when other digits follow one ("4242 4242 4242 4242 12/34"). */
    const withoutCards = text => text.replace(/\d+(?:[ .·–-]\d+)*/g, run => {
      if (run.length < 13) return run;
      const parts = run.split(/([ .·–-])/);
      for (let i = 0; i < parts.length; i += 2) {
        let digits = '';
        for (let j = i; j < parts.length && digits.length < 19; j += 2) {
          digits += parts[j];
          if (isCardNumber(digits)) return withoutCards(parts.slice(0, i).join('')) + '[hidden]' + withoutCards(parts.slice(j + 1).join(''));
        }
      }
      return run;
    });

    /** 'password', 'code', 'card', 'identity' or null: what a field asks for, by its type and its words. */
    const secretKind = (field, name) => {
      const tag = localName(field), type = tag === 'input' ? inputType(field) : '';
      if (type === 'password') state.secrets.add(field);
      const purpose = squash(attribute(field, 'autocomplete')).toLowerCase();
      if (/\bcc-/.test(purpose)) return 'card';
      if (/\bone-time-code\b/.test(purpose)) return 'code';
      if (/\b(?:current|new)-password\b/.test(purpose)) return 'password';
      const plain = word => squash(word).replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Za-z]{3})(\d)/g, '$1 $2').replace(/[_\-.\[\]]+/g, ' ').trim().toLowerCase();
      const words = [name, ...['name', 'id', 'aria-label', 'placeholder', 'title'].map(key => attribute(field, key))].map(plain).join('\n');
      for (const [kind, pattern] of SECRET_WORDS) if (pattern.test(words)) return kind;
      // "Social Security number" can stand above three boxes that only say "First three digits".
      const group = closest(field, 'fieldset, [role="group"]');
      const legend = group && findIn(group, 'legend')[0], heading = group ? plain(attribute(group, 'aria-label') ?? (legend ? wordsIn(legend, field, 120) : '')) : '';
      for (const [kind, pattern] of SECRET_WORDS) if ((kind === 'code' || kind === 'identity') && pattern.test(heading)) return kind;
      // Once a password field, always one, also after "Show password"; and what a page shows as dots is one.
      if (state.secrets.has(field) || !['none', '', undefined].includes(getComputedStyle(field).webkitTextSecurity)) return 'password';
      if (tag === 'input' && attribute(field, 'maxlength') === '1') {
        let near = field;
        for (let i = 0; i < 3 && near; i++) {
          near = up(near);
          if (isElement(near) && findIn(near, 'input[maxlength="1"]').length >= 4) return 'code';
        }
      }
      return null;
    };
    const TYPED = new Set(['text', 'password', 'tel', 'number', 'email', 'search', 'url']);
    const isEditable = element => has(element, 'contenteditable') && attribute(element, 'contenteditable').toLowerCase() !== 'false';
    /** What a field holds now, as text. */
    const contentOf = field => {
      const tag = localName(field);
      return tag === 'input' ? inputValue(field) : tag === 'textarea' ? areaValue(field) : tag === 'select' ? selectedLabel(field) : textContent(field);
    };
    const selectedLabel = menu => [...selectOptions(menu)].find(one => one.selected)?.label ?? '';

    /** What is typed in secret fields, shown or not: pages copy it into other fields, texts and drawings of a card. */
    const hidden = new Set();
    const noteSecrets = root => {
      const all = 'input, textarea, [contenteditable]';
      for (const field of nodeType(root) === 9 ? findInDocument(root, all) : findInShadow(root, all)) {
        const tag = localName(field);
        if (!(tag === 'input' ? TYPED.has(inputType(field)) : tag === 'textarea' || isEditable(field))) continue;
        const kind = secretKind(field, labelled(field)), value = squash(contentOf(field));
        if (!kind || value.length < 3) continue;
        hidden.add(value);
        // A card is often drawn beside its field in groups of four.
        if (kind === 'card') for (const group of value.replace(/\D/g, '').match(/^\d{13,19}$/)?.[0].match(/\d{4}/g) ?? []) hidden.add(group);
      }
    };
    /** `text` without what is typed in a secret field and without card numbers. */
    const withoutSecrets = text => {
      for (const value of [...hidden].sort((a, b) => b.length - a.length)) {
        if (value.length >= 6) { text = text.split(value).join('[hidden]'); continue; }
        // A short one only as a word of its own: a CVC of 737 is not in "7370".
        const exact = value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        text = text.replace(new RegExp(`(?<![\\p{L}\\p{N}])${exact}(?![\\p{L}\\p{N}])`, 'gu'), '[hidden]');
      }
      return withoutCards(text);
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
        if (SILENT.has(tag)) return;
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
