/// What a press on a control would send (`BrowserFormContent`), after
/// `BrowserCommonScript`. Reads only; the page hears nothing.
enum BrowserFormScript {
    /// `sendOf(element)`, for the reading and for the press itself
    /// (`BrowserActionScript`): what is compared must be made the same way.
    static let functions = #"""
    const isConnected = get(Node, 'isConnected');
    const formMethod = get(HTMLFormElement, 'method'), formElements = get(HTMLFormElement, 'elements'), skipsChecks = get(HTMLFormElement, 'noValidate');
    const written = value => JSON.stringify(value, (key, one) => typeof one === 'string' ? one.toWellFormed() : one);
    /** The kind of a secret that `value` carries, whatever the field is called. The name on a card is a name like any other. */
    const signsOf = text => [...bare(text)].filter(one => /[\p{L}\p{N}]/u.test(one)).join('').toLowerCase();
    /** What a row of boxes says: all of it, and each stretch of boxes that hold equally much, because a CVC may stand right after a code. */
    const saidBy = row => {
      const stretches = [];
      row.forEach((text, i) => { if (i && text.length === row[i - 1].length) stretches.at(-1).push(text); else stretches.push([text]); });
      return [row, ...stretches].filter(one => one.length > 1).map(one => one.join(''));
    };
    const carried = value => {
      const secrets = [...state.typed.values(), ...[...state.earlier].map(([text, kind]) => ({ text, kind }))]
        // One box each: the whole code is what the row says.
        .concat(state.boxes.filter(one => one.kind).flatMap(({ row, kind }) => saidBy(row).map(text => ({ text, kind }))))
        .filter(({ text, kind }) => kind && text.length > 2 && (kind !== 'card' || /\d{3}/.test(text)));
      // Three signs, a CVC, are in many numbers: only a value that is nothing else. Longer ones also without their dashes.
      const whole = squash(value), signs = signsOf(whole);
      return holdsCard(value) ? 'card' : secrets.find(({ text }) => text.length < 4 ? whole === text : whole.includes(text) || (signsOf(text).length > 4 && signs.includes(signsOf(text))))?.kind ?? null;
    };
    /** More than this in all forms together is more than anyone reads, and could fill the app's memory. */
    const MOST_SHOWN = 200000;
    let shown = 0;
    const fits = fields => (shown += fields.reduce((sum, one) => sum + one.label.length + one.value.length + (one.name?.length ?? 0) + 40, 0)) <= MOST_SHOWN;
    // The clicked submitter contributes its own field in form order.
    const submitPositions = new WeakMap();
    /** What every button of `form` sends. Many pages send without a form: then everything filled in on the page counts. */
    const contentOfForm = (form, page) => {
      const all = form ? [...formElements(form)] : [...findInDocument(page, 'input, textarea, select')];
      let secret = null, fields = [];
      for (const field of all) {
        const tag = localName(field), type = tag === 'input' ? inputType(field) : '';
        if (form && (tag === 'button' || type === 'submit')) submitPositions.set(field, fields.length);
        if (!['input', 'textarea', 'select'].includes(tag) || matches(field, ':disabled') || ['button', 'submit', 'reset', 'image', 'file'].includes(type)) continue;
        if ((type === 'checkbox' || type === 'radio') && !inputChecked(field)) continue;
        const name = attribute(field, 'name') || null, label = labelled(field) || squash(attribute(field, 'placeholder')) || name;
        const isHidden = type === 'hidden' || box(field).width <= 1 && !(tag === 'input' && inputLabels(field)?.length);
        if (!form && isHidden) continue;
        const choices = tag === 'select' ? [...selectOptions(field)].filter(one => one.selected && !matches(one, ':disabled')) : null;
        const value = choices ? choices.map(one => squash(one.label)).join(', ') : tag === 'textarea' ? areaValue(field) : inputValue(field);
        if (!squash(value) && !(form && name)) continue;
        if (squash(value)) secret ??= (['checkbox', 'radio', 'hidden'].includes(type) ? null : judge(field, label)) ?? carried(value);
        // Keep visible choice labels, but bind approval only to submitted option values.
        const separate = choices && (choices.length !== 1 || choices[0].value !== value);
        fields.push({ label: clean(label || 'No name', 120), value: secret ? '' : String(value), isHidden, name: separate ? null : name });
        if (separate) for (const choice of choices) {
          secret ??= carried(choice.value);
          fields.push({ label: clean((label || 'Choice') + ', as sent', 120), value: secret ? '' : choice.value, isHidden: true, name });
        }
      }
      const isTooLong = !secret && !fits(fields);
      if (secret || isTooLong) fields = [];
      return { fields, secret, isTooLong, text: written({ fields, secret, isTooLong }) };
    };
    const contents = new Map();
    const sendOf = element => {
      const page = documentOf(element), form = element.form ?? closest(element, 'form'), key = form ?? page;
      if (!contents.has(key)) contents.set(key, contentOfForm(form, page));
      const tag = localName(element), type = (attribute(element, 'type') ?? '').toLowerCase();
      const isSubmit = !!form && (tag === 'button' ? !['button', 'reset'].includes(type) : tag === 'input' && ['submit', 'image'].includes(type));
      const on = key => isSubmit ? attribute(element, key) : null, name = on('name'), value = attribute(element, 'value') ?? '';
      let address = null;
      if (form) { try { address = new URL(on('formaction') ?? attribute(form, 'action') ?? '', page.baseURI).href; } catch { address = ''; } }
      // A button with a name is sent too.
      const own = { method: form ? (on('formmethod') ?? formMethod(form)).toUpperCase() : 'POST', address, position: name ? submitPositions.get(element) : null, fields: name ? [{ label: clean(name, 120), value, isHidden: true, name }] : [] };
      return { content: contents.get(key), own, isSubmit, form };
    };
    /** The same text only for the same send. */
    const textOf = send => send.content.text + written(send.own);
    """#

    /// Arguments: `numbers`. Returns JSON: the contents of the forms, and for
    /// each control that is still there which of them it sends, and what more.
    static let source = BrowserCommonScript.source + "\n" + functions + "\n" + #"""
    noteTyped(state.roots);
    state.sends = new Map();
    const forms = [], controls = [];
    for (const number of numbers) {
      const element = state.controls.get(number)?.deref();
      if (!element || !isConnected(element)) continue;
      const send = sendOf(element);
      if (!forms.includes(send.content)) forms.push(send.content);
      if (send.own.fields.length && !fits(send.own.fields)) continue;
      state.sends.set(number, textOf(send));
      controls.push({ number, form: forms.indexOf(send.content), ...send.own, isSubmit: send.isSubmit, secret: send.own.fields.map(one => carried(one.value)).find(one => one) ?? null });
    }
    return written({ forms: forms.map(({ fields, secret, isTooLong }) => ({ fields, secret, isTooLong })), controls });
    """#

    /// Arguments: `texts`. The kind of password, code, card or ID typed on this
    /// page that one of them carries, or "". The secret itself stays in the page.
    static let secretSource = BrowserCommonScript.source + "\n" + functions + "\n" + #"""
    noteTyped(state.roots);
    for (const text of texts) { const kind = carried(text); if (kind) return kind; }
    return '';
    """#
}
