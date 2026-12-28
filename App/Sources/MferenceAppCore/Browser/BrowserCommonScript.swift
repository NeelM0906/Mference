/// What Mference's page scripts share: a document as it is, whatever the page
/// did to its own copy of the built-ins, what must never leave the page, and
/// what a control is called. Goes in front of each script's own source and
/// runs in Mference's script world (`BrowserScript.world`).
enum BrowserCommonScript {
    /// What is kept per document: the numbered controls, the kind of each secret
    /// field, what Mference typed itself, and what anybody else typed (now in a
    /// field, earlier, and in a row of short boxes), and the months and years
    /// chosen in menus that may be a card's expiry. A symbol, because a page
    /// can name an element after any string.
    private static let state = #"""
    const KEY = Symbol.for('mference.browser');
    const state = globalThis[KEY] ??= { controls: new Map(), secrets: new WeakMap(), own: new WeakMap(), near: new WeakMap(), faces: new WeakMap(), sends: new Map(), typed: new Map(), earlier: new Map(), boxes: [], months: new Set(), years: new Set(), roots: [document] };
    """#

    /// Runs when a document starts, before anything can be typed: what is typed
    /// is known also when the page takes the field away and shows the words
    /// before Mference reads it for the first time, and a field that was a
    /// password field once stays one.
    static let watcher = "(() => {\n" + source + "\n" + #"""
      new MutationObserver(changes => {
        for (const { target, oldValue } of changes) if (/^password$/i.test(oldValue ?? '')) state.secrets.set(target, 'password');
      }).observe(document, { subtree: true, attributes: true, attributeFilter: ['type'], attributeOldValue: true });
      const typed = event => {
        try {
          const field = event.composedPath()[0];
          if (isElement(field) && localName(field) === 'select') return hearMenu(field);
          if (!isElement(field) || !takesText(field)) return;
          hear(field);
          if (contentOf(field).length <= 4) hearAround(field);
        } catch {}
      };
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
    const selectedIndex = get(HTMLSelectElement, 'selectedIndex'), controlOf = get(HTMLLabelElement, 'control');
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

    /**
     * What a field's words ask for: what only the person enters. Each pattern sees one label or attribute per line, in lower case.
     * No list is complete, so what may be told of a field never depends on it (`mayTell`).
     */
    const SECRET_WORDS = [
      ['card', /\bcc ?(?:num|number|no|exp|csc|cvc|cvv|name|month|year)|card ?(?:num|number|no\b|holder|code)|card ending|name on card|\bcvv ?2?\b|\bcvc ?2?\b|\bcs[cv]\b|\bcv[nd]\b|\bcid\b|card (?:verification|security)|verification value|\bdigits?\b.*\b(?:back|front)\b|(?:credit|debit) ?card|^(?!.*(?:passport|document|licen|visa\b|coupon|voucher|offer|membership)).*\bexpir|\bexp (?:date|month|year)|^exp$|ablauf|vencimiento|validade|vervaldatum|utl[øo]psdato|pr[üu]f(?:ziffer|nummer)|kontrollziffer|cryptogramme|kortnummer|kaartnummer|numero (?:della )?carta|n[úu]mero do cart[ãa]o|номер карты|カード番号|卡号|카드 ?번호|security code|(?<!\/ ?)\bmm ?\/? ?(?:yy|aa|jj)|(?:valid|good) (?:thru|through|until|till)|g[üu]ltig bis|v[áa]lid[ao] hasta|date d.expiration|caducidad|scadenza|kartennummer|num[ée]ro de (?:la )?(?:carte|tarjeta)/m],
      ['code', /one[ -]?time (?:pass\w*|code|pin|number|token)|\bt?otp\b|\b2 ?(?:fa|step|sv)\b|\bmfa\b|two[ -]?(?:factor|step)|(?:verification|verify|authentication|authenticator|sms|login|recovery|backup|access) (?:code|number)|^(?:enter )?(?:verification|authenticator)$|^(?:enter |the |your )*(?:e ?mail |phone |mobile )?code$|authenticator\b.*\bcode\b|\bkode? sms\b|\bsms kode?\b|код из смс|\d digit (?:number|pin)|(?:\d|four|five|six|eight) digit (?:(?!zip|post|area)\w+ )?code|(?:number|digits|code) (?:that )?(?:we|was|were|has been)\b.*\b(?:sent|texted|emailed)|(?:sent|texted|emailed) (?:you )?(?:a|the) (?:number|digits)|\bcode\b.*(?:sent|texted|emailed|authenticator)|(?:sent|texted|emailed).*\bcode\b|\btan\b|c[óo]digo de (?:verifica|seguri|seguran|acc?es)|code (?:de )?(?:v[ée]rification|s[ée]curit[ée]|secret|confidentiel)|codice di (?:verifica|sicurezza)|(?:best[äa]tigungs|sicherheits|verifizierungs|einmal|zugangs|verificatie)[ -]?code|(?:engangs|sikkerhets|s[äa]kerhets|verifierings|bekreftelses|bekr[æe]ftelses|vahvistus|freischalt)[ -]?(?:kod|koo|cod|pass)|doğrulama kodu|κωδικός|رمز التحقق|קוד אימות|kod weryfikacyjny|код подтверждения|验证码|驗證碼|認証コード|確認コード|인증번호/m],
      ['password', /passw|passcode|passphrase|\bpwd\b|\bpin\b|^pass$|kennwort|contrase|mot de passe|\bsenha\b|wachtwoord|salasana|hasło|lösenord|adgangskode|пароль|密码|密碼|パスワード|暗証|비밀번호|geheimzahl|clave (?:de acceso|secreta)|\bsecret (?:word|answer)|security (?:question|answer)|memorable|maiden name|(?:recovery|seed) phrase|mnemonic|private key|api key|\bnip\b/m],
      ['identity', /social security|\bssn\b|^(?!.*\b(?:country|national\w*|issu\w*|names?|shown|type|expir\w*|date|office|authority)\b).*\bpassport\b|\bpassport (?:no|num|number|id)\b|national (?:id|insurance|identity)|\bni (?:no|num|number)\b|identification (?:no|num|number)|(?:government|state|voter|photo|military|personal)(?: issued)? id\b|^(?:tin|ein|utr|rut|nie)$|known travell?er|\bdl (?:no|number)\b|(?:document|n[úu]mero de document|pi[èe]ce d.identit|documento de ident)\w* ?(?:no|num|number|id\w*)?$|alien (?:registration|number)|\buscis\b|f[øo]dselsnummer|\bcpr\b|c[ée]dula|identity (?:card|number)|\bid (?:card|number)\b|licen[cs]e (?:no|num|number|id)\b|^(?:your )?(?:driver'?s?|driving) licen[cs]e(?: \w\w)?$|tax(?:payer)? (?:id\w*|no|number)|\b(?:itin|dni|nif|cpf|curp|bsn|pesel|nric|tfn)\b|government id|aadhaar|personnummer|ausweis|reisepass|passeport|pasaporte|passaporto|steuer ?(?:id|nummer)|sozialversicherung|s[ée]curit[ée] sociale|seguridad social|codice fiscale|social insurance|^sin$|\bnino\b|nhs (?:no|num|number)|medicare (?:no|num|number)|residen(?:t|ce|tial) (?:id|permit|card)|身份证|身分證|マイナンバー|주민등록/m],
    ];
    /** "Email (we'll send you a code)" asks for an email address. */
    const asked = words => words.replace(/^((?:(?!code|pin|pass)[\w']+ ){0,3}(?:e ?mail|mobile|phone|cell(?: ?phone)?|telephone)(?: address| number| no| or| e ?mail| mobile| phone)*),? (?:we|you|to|so|for|used|where)\b.*$/gm, '$1');
    const kindBy = words => SECRET_WORDS.find(([, pattern]) => pattern.test(asked(words)))?.[0] ?? null;
    /** "cardNumber", "card_number" and "Card number:" are the same words. Cut, as a page can write any length. */
    const plain = words => squash(words).slice(0, 600).replace(/’/g, "'").replace(/#/g, ' number ').replace(/([a-z0-9])([A-Z])/g, '$1 $2').replace(/([A-Za-z]{3})(\d)/g, '$1 $2').replace(/[_\-.:*()\[\]]+/g, ' ')
      .replace(/ +/g, ' ').trim().toLowerCase();

    /**
     * 'password', 'code', 'card', 'identity' or null. Judged once per field, by the name it is reported with, and kept:
     * everything done later on the page goes by the same answer, also after "Show password".
     */
    const judge = (field, name) => {
      // Each frame has watched its own fields.
      const known = state.secrets.get(field) ?? viewOf(documentOf(field))?.[KEY]?.secrets.get(field);
      if (known) { state.secrets.set(field, known); return known; }
      const kind = kindOfSecret(field, name);
      if (kind) state.secrets.set(field, kind);
      return kind;
    };
    /** What the group of fields it stands in is for ("Expiration date" over a month and a year). */
    const kindByHeading = field => {
      const group = closest(field, 'fieldset, [role="group"]'), legend = group && findIn(group, 'legend')[0];
      return group ? kindBy(plain(attribute(group, 'aria-label') ?? (legend ? wordsIn(legend) : ''))) : null;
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
      const length = Number(attribute(field, 'maxlength') ?? 0), isBox = length === 1 || attribute(field, 'size') === '1' || /\b(?:digit|character) \d/.test(words), isCount = /quantity|\bqty\b|\bitems?\b|guests?|adults?|child/.test(plain(name));
      if (!isBox && (length < 1 || length > 4) && !/\bdigits?\b/.test(words)) return null;
      const heading = kindByHeading(field);
      if (heading) return heading;
      for (let near = up(field), i = 0; isBox && !isCount && isElement(near) && i < 3; near = up(near), i++) {
        if (findIn(near, 'input[maxlength="1"], input[size="1"], input[aria-label*="igit"], input[aria-label*="haracter"]').length >= 4) return 'code';
      }
      return null;
    };

    // MARK: What was typed, wherever the page shows it

    const TYPED = new Set(['text', 'password', 'tel', 'number', 'email', 'search', 'url', 'month']);
    const FIELDS = 'input, textarea, [contenteditable], [role="textbox"], [role="searchbox"], [role="spinbutton"]';
    const roleOf = element => squash(attribute(element, 'role')).toLowerCase().split(' ')[0];
    const isEditable = element => has(element, 'contenteditable') && attribute(element, 'contenteditable').toLowerCase() !== 'false';
    const takesText = field => {
      const tag = localName(field);
      return tag === 'input' ? TYPED.has(inputType(field)) : tag === 'textarea' || isEditable(field) || /^(?:textbox|searchbox|spinbutton)$/.test(roleOf(field));
    };
    /** A menu the page draws itself: the words on it are the choice made. */
    const isDrawnMenu = element => !['input', 'select', 'textarea'].includes(localName(element)) && !isEditable(element)
      && !findIn(element, 'input, textarea').length && (roleOf(element) === 'combobox' || (localName(element) === 'button' && attribute(element, 'aria-haspopup') === 'listbox'));
    /** The words in these are what somebody typed or chose, not what the page says. */
    const isContent = element => isDrawnMenu(element) || (localName(element) !== 'input' && takesText(element));
    const selected = menu => selectOptions(menu)[selectedIndex(menu)];
    /** What a field holds now, as the person sees it. */
    const contentOf = field => {
      const tag = localName(field);
      return squash(tag === 'input' ? inputValue(field) : tag === 'textarea' ? areaValue(field) : tag === 'select' ? selected(field)?.label : wordsIn(field, null, 400, true));
    };
    /**
     * The only typed words that may be told: the ones Mference typed there itself, while they are all the field holds, and an
     * address in a field the page marks for an email address.
     */
    const mayTell = (field, text) => state.own.get(field) === text
      || (localName(field) === 'input' && (inputType(field) === 'email' || /(?:^| )email$/i.test(squash(attribute(field, 'autocomplete')))) && /^[^\s@]+@[^\s@]+\.[^\s@.]+$/.test(text));

    /** A page can hold any number of fields with any amount of text in them: this many are looked at, and this much of each is remembered. */
    const MOST_FIELDS = 5000, MOST_TEXT = 8000, A_MOMENT = 500;
    const keep = ({ text, kind }) => {
      state.earlier.set(text, kind ?? state.earlier.get(text) ?? null);
      // Full: what no word list knows for a secret goes first.
      if (state.earlier.size > 200) state.earlier.delete(([...state.earlier].find(([, one]) => !one) ?? [state.earlier.keys().next().value])[0]);
    };
    /**
     * Remembers what stands in a typed field, and every text that stood there, but for mere beginnings of the next one. While a text
     * is erased, what stood for a moment counts too: who typed one sign too many takes it back, and what is left is the real one.
     */
    const hear = field => {
      const whole = contentOf(field), text = whole.slice(0, MOST_TEXT), kind = judge(field, labelled(field)), last = state.typed.get(field);
      if (mayTell(field, whole) && !kind) return;
      const grows = !last || text.startsWith(last.text), shrinks = !grows && last.text.startsWith(text), isSame = last?.text === text, now = performance.now();
      const isPassed = shrinks && last.isShorter && now - last.since < A_MOMENT && !(text === '' && last.text.length > 1 && /\d/.test(last.text));
      if (!grows && !isPassed) keep(last);
      state.typed.delete(field);
      if (text) state.typed.set(field, { text, kind: kind ?? (grows || shrinks ? last?.kind : null) ?? null, isShorter: shrinks || (isSame && last.isShorter), since: isSame ? last.since : now });
      if (state.typed.size > 200) { const [oldest, what] = state.typed.entries().next().value; keep(what); state.typed.delete(oldest); }
    };
    /** One number typed over several boxes: every row of short texts, as far as it was filled in. */
    const hearBoxes = fields => {
      let row = [], kind = null;
      const end = () => {
        const all = row.join('\n');
        if (row.length > 1 && row.length <= 64 && !state.boxes.some(one => one.all.startsWith(all))) {
          state.boxes = [...state.boxes.filter(one => !all.startsWith(one.all)), { all, row, kind }].slice(-40);
        }
        row = []; kind = null;
      };
      for (const field of fields) {
        const text = takesText(field) ? contentOf(field) : '';
        if (!text || text.length > 4) { end(); continue; }
        row.push(text);
        kind ??= state.secrets.get(field) ?? null;
      }
      end();
    };

    const isYear = text => /^20\d\d$/.test(text) && +text >= new Date().getFullYear() - 1;
    // The first ones say enough: a list of years to be born in starts now, but goes back.
    const choicesOf = element => localName(element) === 'select' ? Array.from({ length: Math.min(selectOptions(element).length, 40) }, (_, i) => squash(selectOptions(element)[i].label)) : [];
    const areYears = choices => { const years = choices.filter(one => /\d/.test(one)); return years.length > 4 && years.every(isYear); };
    const areMonths = choices => choices.filter(one => /\d/.test(one)).map(one => parseInt(one)).join() === '1,2,3,4,5,6,7,8,9,10,11,12';
    /** Remembers what may be a card's expiry in a menu, because a page can take the menu away and say what was chosen. Not a number of guests: "$2.31" is a price. */
    const hearMenu = menu => {
      const text = contentOf(menu), month = +/^(\d{1,2})\b/.exec(text)?.[1];
      if (!isYear(text) && !(month > 0 && month < 13)) return;
      const choices = choicesOf(menu), mayBe = isYear(text) ? areYears(choices) : areMonths(choices);
      if (!mayBe && kindByHeading(menu) !== 'card' && judge(menu, labelled(menu)) !== 'card') return;
      if (month < 13) state.months.add(month); else if (state.years.size < 20) state.years.add(text);
    };

    const MOST_AROUND = 40;
    /** The typed fields under `root`, open shadow trees included, in the page's order; as far as `left` elements go. */
    const fieldsUnder = (root, left = { elements: 2000 }, found = []) => {
      const inside = isElement(root) && shadowRoot(root);
      if (inside) fieldsUnder(inside, left, found);
      for (const one of (isElement(root) ? findIn : findInShadow)(root, '*')) {
        if (--left.elements < 0 || found.length > MOST_AROUND) break;
        if (matches(one, FIELDS)) found.push(one);
        const shadow = shadowRoot(one);
        if (shadow) fieldsUnder(shadow, left, found);
      }
      return found;
    };
    /**
     * Hears the short fields beside this one. Each box of a code can stand deep in wrappers, or in a shadow tree of its own: go up
     * while there are few fields. At each step, because further up other short fields may stand right before the code.
     */
    const hearAround = field => {
      const isDeep = nodeType(rootOf(field)) === 11, left = { elements: 4000 };
      let heard = 1;
      for (let around = up(field), i = 0; isElement(around) && i < 16; around = up(around), i++) {
        const all = isDeep ? fieldsUnder(around, left) : [...findIn(around, FIELDS)], at = all.indexOf(field), isMany = all.length > MOST_AROUND;
        if (left.elements < 0) break;
        if (at >= 0 && all.length > heard) hearBoxes(isMany ? all.slice(Math.max(0, at - 20), at + 20) : all);
        if (isMany) break;
        heard = all.length;
      }
    };

    /** Digits of the card and ID numbers typed on the page, everything else typed by the pattern that finds it, and codes without signs between. */
    const cards = new Set(), copies = new Map(), codes = new Set();
    /**
     * Finds copies of a typed text from here on. Of a secret field that is any text; of others, one word with a digit in it or a
     * number, like most codes and passwords. Other words are all over a page ("kettle", after a search for it).
     */
    const note = (kind, text) => {
      if (text.length > 400) { for (let at = 0; at < Math.min(text.length, MOST_TEXT); at += 200) note(kind, text.slice(at, at + 200)); return; }
      const digits = text.replace(/\D/g, ''), signs = [...bare(text)].filter(one => /[\p{L}\p{N}]/u.test(one)), isShort = signs.length < 6;
      if (!kind && (signs.length < 4 || !digits || (/\s/.test(text) && /\p{L}/u.test(text)))) return;
      if (isCardNumber(digits) || (kind === 'card' && digits.length > 12)) return cards.add(digits);
      if (kind === 'identity' && digits.length > 7) cards.add(digits);
      // The name on a card is a name like any other.
      if (text.length < 3 || (kind === 'card' && digits.length < 3)) return;
      const word = signs.join('').toLowerCase();
      const find = (source, isWord, isExact = true) => {
        // As words of their own: a CVC of 737 is not in "7370", but is in "CVC737".
        const edge = /\p{L}/u.test(text) ? '[\\p{L}\\p{N}]' : '\\d', whole = isWord ? `(?<!${edge})${source}(?!${edge})` : source;
        copies.set(whole, { signs: isExact ? word : '' });
      };
      // Also in pieces that stand beside each other.
      const escaped = [...text].map(one => one.replace(/[.*+?^${}()|[\]\\\/]/, '\\$&'));
      find(escaped.join(isShort ? '' : ' ?'), isShort);
      if (signs.length < 3) return;
      // "884 213", "987654321" for "987-65-4321", or a dash between two groups.
      if (signs.length > 3 && signs.length <= 40) find(signs.join('[^\\p{L}\\p{N}]{0,3}'), true);
      if (digits && signs.length <= 12) codes.add(word);
      // A card's "12/34" is also "12 / 2034", and a month field holds "2034-12".
      const [, month, year] = (kind === 'card' && /^0?(\d{1,2})\D{0,3}(?:20)?(\d\d)$/.exec(text.replace(/^(\d{4})-(\d\d)$/, '$2/$1'))) || [];
      if (year) find(`0?${month}[^\\p{L}\\p{N}]{0,3}(?:20)?${year}`, true, false);
    };
    /**
     * `shown` and every other document of this site and open shadow tree, shown or not, as far as 40,000 elements go: a copy of
     * what was typed there can stand anywhere.
     */
    const everyRoot = shown => {
      const all = new Set(shown);
      let left = 40000;
      for (const root of all) {
        for (const one of (nodeType(root) === 9 ? findInDocument : findInShadow)(root, '*')) {
          if (--left < 0) return [...all];
          const inside = localName(one) === 'iframe' ? frameDocument(one) : shadowRoot(one);
          if (inside) all.add(inside);
        }
      }
      return [...all];
    };
    /** Hears every typed field under `roots`, shown or not (pages keep hidden twins of a password field), and notes all that was ever typed. */
    const noteTyped = (roots, words = []) => {
      for (const root of roots) {
        const fields = [...(nodeType(root) === 9 ? findInDocument : findInShadow)(root, FIELDS)].slice(0, MOST_FIELDS).filter(takesText);
        for (const field of fields) {
          hear(field);
          // At once, as there may be more fields than are remembered.
          const text = contentOf(field), kind = state.secrets.get(field);
          if (kind || (!mayTell(field, text) && !words.includes(text))) note(kind, text);
        }
        hearBoxes(fields);
        [...(nodeType(root) === 9 ? findInDocument : findInShadow)(root, 'select')].slice(0, MOST_FIELDS).forEach(hearMenu);
      }
      // Boxes with a shadow tree each stand beside each other all the same.
      hearBoxes(roots.filter(root => nodeType(root) === 11).slice(0, MOST_FIELDS).flatMap(root => [...findInShadow(root, FIELDS)].slice(0, MOST_AROUND)));
      // Each frame has watched its own fields.
      for (const heard of new Set([state, ...roots.filter(root => nodeType(root) === 9).map(root => viewOf(root)?.[KEY])])) {
        if (!heard) continue;
        for (const { kind, text } of heard.typed.values()) if (kind || !words.includes(text)) note(kind, text);
        for (const [text, kind] of heard.earlier) if (kind || !words.includes(text)) note(kind, text);
        for (const month of heard.months) for (const year of heard.years) note('card', `${month}/${year}`);
        for (const { kind, row } of heard.boxes) {
          for (let from = 0; from < row.length - 1; from++) for (let to = from + 2; to <= row.length && to <= from + 10; to++) note(kind, row.slice(from, to).join(''));
        }
      }
    };
    const isCardNumber = digits => {
      // Fifteen digits are an Amex card, or the number of a phone.
      if (!/^(?:[3-6]|2[2-7]|8[12])\d{12,18}$/.test(digits) || (digits.length === 15 && !/^3[47]/.test(digits))) return false;
      let sum = 0;
      for (let i = 0; i < digits.length; i++) {
        let digit = +digits[digits.length - 1 - i];
        if (i % 2 && (digit *= 2) > 9) digit -= 9;
        sum += digit;
      }
      return sum % 10 === 0;
    };
    /** Where card numbers stand in `text`, each as [from, to], also when other digits follow one ("4242 4242 4242 4242 12/34"). */
    const cardsIn = text => [...text.matchAll(/\d+(?:[ -]\d+)*/g)].flatMap(({ 0: run, index }) => {
      const parts = run.length < 13 ? [] : [...run.matchAll(/\d+/g)], found = [];
      for (let i = 0; i < parts.length; i++) {
        let digits = '', end = i;
        while (end < parts.length && digits.length < 19 && !isCardNumber(digits += parts[end][0])) end++;
        if (!isCardNumber(digits)) continue;
        found.push([index + parts[i].index, index + parts[end].index + parts[end][0].length]);
        i = end;
      }
      return found;
    });
    /**
     * Whether a text holds a card number, however it is written: "4242.4242…", "4242/4242…", wide digits.
     * Stricter than for page text, where dates and prices stand side by side.
     */
    const holdsCard = text => { const digits = squash(String(text).normalize('NFKC').replace(/(?<!\d)\d{1,2}([\/.-])\d{1,2}\1(?:\d{4}|\d\d)(?!\d)/g, ' day ')).replace(/(?<=\d)[^\p{L}\p{N}]+(?=\d)/gu, ' '); return cardsIn(digits).length > 0; };
    /** Letters and digits as they look, without accents and in one width: "4\u0301" is a 4 to a reader. */
    const bare = text => squash(text.normalize('NFKD').replace(/\p{M}/gu, ''));
    /** `text` without any copy of a secret, also when signs were joined to its letters. */
    const withoutSecrets = text => {
      const seen = withoutCopies(text), letters = bare(seen), rest = withoutCopies(letters);
      return rest === letters ? seen : rest;
    };
    /**
     * `text` with `mark` in place of every card number, every copy of a typed text and every part of a typed long number. All are
     * looked for in the text as it is, and what they cover together goes: taking one out first would leave the rest of another.
     */
    const marked = (text, mark) => {
      const found = cardsIn(text), add = pattern => { for (const one of text.matchAll(pattern)) found.push([one.index, one.index + one[0].length]); };
      // Most lines hold none: looking for the letters and digits alone is much faster than every pattern.
      const word = text.replace(/[^\p{L}\p{N}\p{M}]+/gu, '').toLowerCase(), letters = bare(word), digits = text.replace(/\D/g, '');
      // So each is made when it is first needed: a page can have thousands of fields.
      for (const [source, copy] of copies) if (word.includes(copy.signs) || letters.includes(copy.signs)) add(copy.pattern ??= new RegExp(source, 'giu'));
      // Also right beside other digits: "424242424242424212/34".
      for (const one of cards) if (digits.includes(one)) add(new RegExp([...one].join('[ -]?'), 'g'));
      if (cards.size) for (const one of text.matchAll(/\d{4,}/g)) if ([...cards].some(card => card.includes(one[0]))) found.push([one.index, one.index + one[0].length]);
      let rest = '', at = 0;
      for (const [from, to] of found.sort((a, b) => a[0] - b[0])) {
        if (from >= at) rest += text.slice(at, from) + mark;
        at = Math.max(at, to);
      }
      return rest + text.slice(at);
    };
    /** Twice, as what stood right beside a copy can be one of its own: the "12/34" after a card number. The mark is no character of any text. */
    const withoutCopies = text => {
      const once = marked(text, '\uFFFF');
      return once === text ? text : marked(once, '\uFFFF').replaceAll('\uFFFF', '[hidden]');
    };
    /** A number of three or four signs that is all a text says, like a year: "2029 ✓". Beside its like, one that is hidden tells what it is. */
    const numberIn = text => /^\d{3,4}$/.exec(squash(text).replace(/[^\p{L}\p{N}]+/gu, ''))?.[0] ?? '';
    /** One line of page text that may leave the page. */
    const clean = (text, limit) => cut(withoutSecrets(squash(text)), limit);

    // MARK: Names

    const SILENT = new Set(['script', 'style', 'noscript', 'template', 'head', 'select', 'datalist', 'textarea', 'canvas', 'video', 'audio', 'object', 'embed']);
    /** The words inside an element, pictures' descriptions included. */
    const wordsIn = (element, except, limit = 400, isOwn = false) => {
      const parts = [];
      let length = 0, visited = 0;
      const visit = (node, depth) => {
        if (length > limit || depth > 200 || ++visited > 1000 || node === except) return;
        if (nodeType(node) === 3) { const text = squash(node.data); if (text) { parts.push(text); length += text.length; } return; }
        if (!isElement(node)) return;
        const tag = localName(node);
        // What is typed in a field is no part of what stands around it.
        if (SILENT.has(tag) || (!(isOwn && node === element) && isContent(node))) return;
        const style = node === element ? null : getComputedStyle(node);
        if (style && (style.display === 'none' || style.visibility !== 'visible' || parseFloat(style.opacity) < 0.1)) return;
        const said = tag === 'img' ? attribute(node, 'alt') : tag === 'svg' ? attribute(node, 'aria-label') : null;
        if (said) { parts.push(said); length += said.length; }
        for (const child of children(node)) visit(child, depth + 1);
      };
      visit(element, 0);
      return squash(parts.join(' '));
    };
    /**
     * The labels of a field. To find them the engine goes through the whole page for each field that has none, so a reading
     * looks them up once, in `labelsIn`. Whatever runs while the page can change leaves that null.
     */
    let labelsIn = null;
    const labelsOf = element => {
      const tag = localName(element);
      if (!labelsIn) return [...(tag === 'input' ? inputLabels(element) : tag === 'textarea' ? areaLabels(element) : tag === 'select' ? selectLabels(element) : null) ?? []];
      const root = rootOf(element);
      if (!labelsIn.has(root)) labelsIn.set(root, Map.groupBy([9, 11].includes(nodeType(root)) ? (nodeType(root) === 9 ? findInDocument : findInShadow)(root, 'label') : [], controlOf));
      return labelsIn.get(root).get(element) ?? [];
    };
    /** What a control says and leads to. A press is judged by it, so when any of it changed since the reading, nothing is pressed. */
    const faceOf = element => JSON.stringify([ownNameOf(element), location.pathname, documentOf(element).baseURI, squash(textContent(element)), wordsIn(element), labelled(element),
      // Words a style sheet writes. Without any it can be a ripple, which comes with the press itself.
      ...['::before', '::after'].map(part => getComputedStyle(element, part).content).filter(one => one !== 'none' && one !== 'normal' && /[\p{L}\p{N}]/u.test(one)),
      ...['type', 'value', 'aria-label', 'title', 'alt', 'href', 'target', 'download', 'name', 'form', 'formaction', 'formmethod', 'role'].map(key => attribute(element, key))]);
    const labelled = element => {
      const ids = squash(attribute(element, 'aria-labelledby'));
      if (ids) {
        const root = rootOf(element);
        const find = nodeType(root) === 9 ? Document.prototype.getElementById : DocumentFragment.prototype.getElementById;
        const said = squash(ids.split(' ').slice(0, 8).map(id => { try { const at = find.call(root, id); return at && !contains(element, at) ? wordsIn(at, element) : ''; } catch { return ''; } }).join(' '));
        if (said) return said;
      }
      const label = squash(attribute(element, 'aria-label'));
      if (label) return label;
      return squash(labelsOf(element).map(one => wordsIn(one, element)).join(' '));
    };
    """#
}
