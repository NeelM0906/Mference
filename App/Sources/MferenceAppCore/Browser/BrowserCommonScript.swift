/// What Mference's page scripts share: a document as it is, whatever the page
/// did to its own copy of the built-ins, what must never leave the page, and
/// what a control is called. Goes in front of each script's own source and
/// runs in Mference's script world (`BrowserScript.world`).
enum BrowserCommonScript {
    /// What is kept per document: the numbered controls, the kind of each secret
    /// field, what was typed in them, the fields whose contents the last reading
    /// held back, and those it would not trust with a code in them. A symbol,
    /// because a page can name an element after any string.
    private static let state = #"""
    const KEY = Symbol.for('mference.browser');
    const state = globalThis[KEY] ??= { controls: new Map(), secrets: new WeakMap(), typed: new Map(), heldBack: new WeakSet(), inDoubt: new WeakSet(), roots: [document] };
    """#

    /// Runs when a document starts, before anything can be typed: a field that
    /// was a password field once stays one, and what was typed in a secret
    /// field is known, also when the page takes the field away and shows the
    /// words before Mference reads it for the first time.
    static let watcher = "(() => {\n" + source + "\n" + #"""
      new MutationObserver(changes => {
        for (const { target, oldValue } of changes) if (/^password$/i.test(oldValue ?? '')) state.secrets.set(target, 'password');
      }).observe(document, { subtree: true, attributes: true, attributeFilter: ['type'], attributeOldValue: true });
      const typed = event => { try { const field = event.composedPath()[0]; if (isElement(field) && takesText(field)) remember(field, judge(field, labelled(field))); } catch {} };
      for (const kind of ['input', 'change']) addEventListener(kind, typed, true);
    })();
    """#

    static let source = state + "\n" + #"""

    // A form field named "parentNode" or an image named "body" would answer in place of the
    // real property. The prototypes' own accessors cannot be replaced that way.
    const get = (type, key) => { const own = Object.getOwnPropertyDescriptor(type.prototype, key).get; return node => own.call(node); };
    const call = (type, key) => { const own = type.prototype[key]; return (node, ...values) => own.apply(node, values); };
    const nodeType = get(Node, 'nodeType'), parentNode = get(Node, 'parentNode'), childNodes = get(Node, 'childNodes');
    const textContent = get(Node, 'textContent'), documentOf = get(Node, 'ownerDocument');
    const contains = call(Node, 'contains'), rootOf = call(Node, 'getRootNode');
    const ownNameOf = get(Element, 'localName'), namespace = get(Element, 'namespaceURI');
    /** An <input> inside a drawing is no input: only its name is the same. */
    const localName = node => { const name = ownNameOf(node); return namespace(node) === 'http://www.w3.org/1999/xhtml' || ['svg', 'style', 'script'].includes(name) ? name : 'drawing'; };
    const shadowRoot = get(Element, 'shadowRoot');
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
      ['card', /\bcc ?(?:num|number|no|exp|csc|cvc|cvv|name|month|year)|card ?(?:num|number|no\b|holder|code)|name on card|\bcvv ?2?\b|\bcvc ?2?\b|\bcs[cv]\b|\bcvn\b|card verification|\bdigits\b.*\bback\b|(?:credit|debit) ?card|\bexpir|\bexp (?:date|month|year)|^exp$|ablauf|vencimiento|validade|vervaldatum|utl[øo]psdato|pr[üu]f(?:ziffer|nummer)|kontrollziffer|cryptogramme|kortnummer|kaartnummer|numero (?:della )?carta|n[úu]mero do cart[ãa]o|номер карты|カード番号|卡号|카드 ?번호|security code|(?<!\/ ?)\bmm ?\/? ?(?:yy|aa|jj)|valid (?:thru|through|until|till)|g[üu]ltig bis|v[áa]lid[ao] hasta|date d.expiration|caducidad|scadenza|kartennummer|num[ée]ro de (?:la )?(?:carte|tarjeta)/m],
      ['code', /one[ -]?time|\bt?otp\b|\b2 ?fa\b|\bmfa\b|two[ -]?factor|(?:verification|verify|authentication|authenticator|sms|login|recovery|backup|access) code|^(?:enter )?verification$|(?:\d|four|five|six|eight) digit (?:(?!zip|post|area)\w+ )?code|(?:number|digits|code) (?:that )?(?:we|was|were|has been)\b.*\b(?:sent|texted|emailed)|(?:sent|texted|emailed) (?:you )?(?:a|the) (?:number|digits)|\bcode\b.*(?:sent|texted|emailed|authenticator)|(?:sent|texted|emailed).*\bcode\b|\btan\b|c[óo]digo de (?:verifica|seguri|seguran|acc?es)|code (?:de )?(?:v[ée]rification|s[ée]curit[ée]|secret|confidentiel)|codice di (?:verifica|sicurezza)|(?:best[äa]tigungs|sicherheits|verifizierungs|einmal|zugangs|verificatie)[ -]?code|kod weryfikacyjny|код подтверждения|验证码|驗證碼|認証コード|確認コード|인증번호/m],
      ['password', /passw|passcode|passphrase|\bpwd\b|\bpin\b|^pass$|kennwort|contrase|mot de passe|\bsenha\b|wachtwoord|salasana|hasło|lösenord|adgangskode|пароль|密码|密碼|パスワード|暗証|비밀번호|geheimzahl|clave (?:de acceso|secreta)|\bsecret (?:word|answer)|security (?:question|answer)|memorable|maiden name|(?:recovery|seed) phrase|mnemonic|private key|api key|\bnip\b/m],
      ['identity', /social security|\bssn\b|^(?!.*\b(?:country|national\w*|issu\w*|names?|shown|type|expir\w*|date|office|authority)\b).*\bpassport\b|\bpassport (?:no|num|number|id)\b|\bdocument (?:no|num|number|id)\b|national (?:id|insurance|identity)|(?:government|state|voter|photo|military)(?: issued)? id\b|alien (?:registration|number)|\buscis\b|f[øo]dselsnummer|\bcpr\b|c[ée]dula|identity (?:card|number)|\bid (?:card|number)\b|licen[cs]e (?:no|num|number|id)\b|^(?:your )?(?:driver'?s?|driving) licen[cs]e$|tax(?:payer)? (?:id\w*|no|number)|\b(?:itin|dni|nif|cpf|curp|bsn|pesel|nric|tfn)\b|government id|aadhaar|personnummer|ausweis|reisepass|passeport|pasaporte|passaporto|steuer ?(?:id|nummer)|sozialversicherung|s[ée]curit[ée] sociale|seguridad social|codice fiscale|social insurance|^sin$|\bnino\b|nhs (?:no|num|number)|medicare (?:no|num|number)|resident(?:ial|ce)? (?:id|permit|card)|身份证|身分證|マイナンバー|주민등록/m],
    ];
    /** "Email (we'll send you a code)" asks for an email address. */
    const asked = words => words.replace(/^((?:(?:enter )?your )?(?:e ?mail|mobile|phone|cell(?: ?phone)?|telephone)(?: address| number| no)*),? (?:we|you|to|so|for|used|where)\b.*$/gm, '$1');
    const kindBy = words => SECRET_WORDS.find(([, pattern]) => pattern.test(asked(words)))?.[0] ?? null;
    /** Words that often name a secret, and the ones that make them harmless again. In doubt the contents are held back. */
    const HARMLESS = /zip|post(?:al|code)?\b|plz|promo|discount|coupon|gift|voucher|rabatt|country|area|dial|product|item|booking|reservation|reference|referral|tracking|colou?r|language|key ?words?/;
    const isDoubtful = words => /\b(?:codes?|keys?|tokens?|secrets?|pins?|kode?|c[óo]digo|codice|clave|iban|bic|routing|account (?:no|num|number))\b|コード|码|碼|код|코드/.test(asked(words)) && !HARMLESS.test(words);
    /** One word with a digit in it, like most codes and passwords. */
    const looksLikeSecret = (text, length) => text.length >= length && /\d/.test(text) && (/^[\d -]+$/.test(text) || (!/\s/.test(text) && !/@.+\./.test(text)));
    /** "cardNumber", "card_number" and "Card number:" are the same words. Cut, as a page can write any length. */
    const plain = words => squash(words).slice(0, 600).replace(/’/g, "'").replace(/#/g, ' number ').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Za-z]{3})(\d)/g, '$1 $2').replace(/[_\-.:*()\[\]]+/g, ' ')
      .replace(/ +/g, ' ').trim().toLowerCase();

    /**
     * 'password', 'code', 'card', 'identity' or null. Judged once per field, by the name it is reported with, and kept:
     * the reading and everything done later on the page go by the same answer, also after "Show password".
     */
    const judge = (field, name) => {
      // Each frame has watched its own fields.
      const known = state.secrets.get(field) ?? viewOf(documentOf(field))?.[KEY]?.secrets.get(field);
      if (known) { state.secrets.set(field, known); return known; }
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
      const length = Number(attribute(field, 'maxlength') ?? 0), isBox = length === 1 || attribute(field, 'size') === '1' || /\b(?:digit|character) \d/.test(words), isCount = /quantity|\bqty\b|\bitems?\b|guests?|adults?|child/.test(words);
      if (!isBox && (length < 1 || length > 4) && !/\bdigits?\b/.test(words)) return null;
      const group = closest(field, 'fieldset, [role="group"]'), legend = group && findIn(group, 'legend')[0];
      const heading = group ? kindBy(plain(attribute(group, 'aria-label') ?? (legend ? wordsIn(legend) : ''))) : null;
      if (heading) return heading;
      for (let near = up(field), i = 0; isBox && !isCount && isElement(near) && i < 3; near = up(near), i++) {
        if (findIn(near, 'input[maxlength="1"], input[size="1"], input[aria-label*="igit"], input[aria-label*="haracter"]').length >= 4) return 'code';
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
      return squash(tag === 'input' ? inputValue(field) : tag === 'textarea' ? areaValue(field) : tag === 'select' ? selected(field)?.label : wordsIn(field, null, 400, true));
    };

    /** Digits of the card and ID numbers typed on the page, every other secret by the pattern that finds it, and the short ones without signs between. */
    const cards = new Set(), copies = new Map(), codes = new Set();
    const note = (kind, value) => {
      const digits = value.replace(/\D/g, '');
      if (kind === 'card' && digits.length > 12) return cards.add(digits);
      if (kind === 'identity' && digits.length > 7) cards.add(digits);
      // The name on a card is a name like any other.
      if (value.length < 3 || (kind === 'card' && digits.length < 3)) return;
      // As words of their own: a CVC of 737 is not in "7370", but is in "CVC737".
      const edge = /\p{L}/u.test(value) ? '[\\p{L}\\p{N}]' : '\\d', alone = source => `(?<!${edge})${source}(?!${edge})`;
      const find = (source, length) => copies.set(source, { kind, length, pattern: new RegExp(source, 'giu') });
      for (const one of new Set([value, bare(value)])) {
        const exact = one.replace(/[.*+?^${}()|[\]\\\/]/g, '\\$&');
        if (one === value || one.length >= 6) find(one.length < 6 ? alone(exact) : exact, one.length);
      }
      // A code or number is the same one as "884 213", "987-65-4321" or a digit in each of six boxes.
      const signs = [...bare(value).replace(/[\s.\-–\/]/g, '')];
      if (signs.length < 4 || signs.length > 40 || !signs.every(one => /[\p{L}\p{N}]/u.test(one)) || !signs.some(one => /\d/.test(one))) return;
      if (signs.length <= 12) codes.add(signs.join('').toLowerCase());
      find(alone(signs.join(signs.length < 6 ? ' ' : '(?: ?[.\\-–\\/|] ?| )?')), signs.length);
    };
    /** Keeps what was last typed in a secret field, for when the page has taken the field away and shows it. */
    const remember = (field, kind, value = kind ? contentOf(field) : '') => {
      if (!value) return;
      state.typed.delete(field);
      state.typed.set(field, { kind, value });
      if (state.typed.size > 60) state.typed.delete(state.typed.keys().next().value);
    };
    /** Notes what is typed in every secret field under `roots`, shown or not: pages keep hidden twins of a password field. */
    const noteSecrets = roots => {
      for (const root of roots) {
        // One number over several boxes is one secret.
        let boxes = null;
        const endBoxes = () => { if (boxes?.count > 1) remember(boxes.field, boxes.kind, boxes.text); boxes = null; };
        for (const field of (nodeType(root) === 9 ? findInDocument : findInShadow)(root, 'input, textarea, [contenteditable]')) {
          if (!takesText(field)) continue;
          const kind = judge(field, labelled(field)), text = kind ? contentOf(field) : '';
          if (kind) { remember(field, kind, text); note(kind, text); }
          if (!kind || !text || text.length > 4 || (boxes && boxes.kind !== kind)) endBoxes();
          if (kind && text && text.length <= 4) { boxes ??= { field, kind, text: '', count: 0 }; boxes.text += text; boxes.count++; }
        }
        endBoxes();
        if (nodeType(root) !== 9) continue;
        for (const { kind, value } of viewOf(root)?.[KEY]?.typed.values() ?? []) note(kind, value);
      }
      for (const { kind, value } of state.typed.values()) note(kind, value);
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
    /** Letters and digits as they look, without accents and in one width: "4\u0301" is a 4 to a reader. */
    const bare = text => squash(text.normalize('NFKD').replace(/\p{M}/gu, ''));
    /** `text` without any copy of a secret, also when signs were joined to its letters. */
    const withoutSecrets = text => {
      const seen = withoutCopies(text), letters = bare(seen), rest = withoutCopies(letters);
      return rest === letters ? seen : rest;
    };
    /** Whole card numbers first, then the longest of the rest, then parts of long numbers. */
    const withoutCopies = text => {
      text = withoutCards(text);
      for (const { pattern } of [...copies.values()].sort((a, b) => b.length - a.length)) text = text.replace(pattern, '[hidden]');
      return cards.size ? text.replace(/\d{4,}/g, part => [...cards].some(one => one.includes(part)) ? '[hidden]' : part) : text;
    };
    /** One line of page text that may leave the page. */
    const clean = (text, limit) => cut(withoutSecrets(squash(text)), limit);

    // MARK: Names

    const SILENT = new Set(['script', 'style', 'noscript', 'template', 'head', 'select', 'datalist', 'textarea', 'canvas', 'video', 'audio', 'object', 'embed']);
    /** The words inside an element, pictures' descriptions included. */
    const wordsIn = (element, except, limit = 400, isOwn = false) => {
      const parts = [];
      let length = 0;
      const visit = (node, depth) => {
        if (length > limit || depth > 200 || node === except) return;
        if (nodeType(node) === 3) { const text = squash(node.data); if (text) { parts.push(text); length += text.length; } return; }
        if (!isElement(node)) return;
        const tag = localName(node);
        // What is typed in a secret field is no part of what stands around it.
        if (SILENT.has(tag) || (!(isOwn && node === element) && (state.secrets.has(node) || state.heldBack.has(node)))) return;
        const style = node === element ? null : getComputedStyle(node);
        if (style && (style.display === 'none' || style.visibility !== 'visible' || parseFloat(style.opacity) < 0.1)) return;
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
