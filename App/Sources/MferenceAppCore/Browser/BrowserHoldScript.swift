/// Holds what a page sends by script (`BrowserSendGuard`). Runs in the page's
/// own world, at document start, in every frame, before any script of the
/// page: only there can a page's own `fetch` be reached.
///
/// Each send asks Mference through a message that carries its own reply, so
/// there is no function on the page that could let one through. It keeps its
/// own copies of the built-ins it uses: a page that changes them later cannot
/// make the question show something other than what is sent.
///
/// Nothing here waits for the person with the page paused. What must be
/// answered at once (a synchronous request, a worker the page wrote itself)
/// asks with `prompt()`, which Mference answers without a question: refused
/// while the page is held.
enum BrowserHoldScript {
    /// `secret` marks our own prompts, so a page's prompt never passes for one.
    static func source(secret: String) -> String { template.replacingOccurrences(of: "__SECRET__", with: secret) }

    private static let template = #"""
    (() => {
      'use strict';
      const handler = window.webkit?.messageHandlers?.mferenceSend;
      if (!handler) return;
      const w = window, post = handler.postMessage.bind(handler), oPrompt = w.prompt;
      const { apply, construct, defineProperty, getOwnPropertyDescriptor } = Reflect, { getOwnPropertyDescriptors } = Object, { stringify } = JSON;
      const oURL = w.URL, oPromise = w.Promise, oFetch = w.fetch, oRequest = w.Request, oResponse = w.Response, oFormData = w.FormData;
      // Neither copying nor checking the private copy may hand it to a page-defined method.
      const isInstance = Function.prototype[Symbol.hasInstance];
      const { append: appendField, forEach: forEachField } = oFormData.prototype;
      const oParams = w.URLSearchParams, oBytes = w.Uint8Array, oTypeError = w.TypeError, oException = w.DOMException, oClone = w.structuredClone, isArray = Array.isArray;
      const oDocument = w.Document, oBlob = w.Blob, methodOf = getOwnPropertyDescriptor(oRequest.prototype, 'method').get, urlOf = getOwnPropertyDescriptor(oRequest.prototype, 'url').get;
      const hrefOf = getOwnPropertyDescriptor(oURL.prototype, 'href').get, baseOf = getOwnPropertyDescriptor(Node.prototype, 'baseURI').get;
      const string = String, upper = string.prototype.toUpperCase, slice = string.prototype.slice, starts = string.prototype.startsWith;

      const absolute = address => { try { return apply(hrefOf, new oURL(address, apply(baseOf, document, [])), []); } catch { return string(address); } };
      // A page can write an address or a body of any length. What Mference does not get, it counts.
      const start = (words, most) => apply(slice, words, [0, most]);
      const ask = (kind, method, address, body) => {
        if (body === null) return post({ kind, method, url: start(absolute(address), 8000), body: '', left: 0, isUnreadable: true });
        const whole = absolute(address), url = start(whole, 8000), shown = start(body, 200000);
        return post({ kind, method, url, body: shown, left: whole.length - url.length + body.length - shown.length });
      };
      /** For calls that must answer at once. Null where a frame may not ask. */
      const askNow = (method, address) => apply(oPrompt, w, ['__SECRET__' + stringify({ method, url: start(absolute(address), 8000) })]);
      const reads = method => method === 'GET' || method === 'HEAD' || method === 'OPTIONS';
      const replace = (owner, key, value) => defineProperty(owner, key, { value, writable: true, configurable: true, enumerable: true });
      const then = oPromise.prototype.then, after = (promise, next) => apply(then, promise, [next]);

      // The bytes the person reads must be the bytes that leave: a copy, taken at once.
      const decoder = new w.TextDecoder('utf-8', { fatal: true, ignoreBOM: true }), decode = decoder.decode;
      const readAll = oResponse.prototype.arrayBuffer, cloneRequest = oRequest.prototype.clone, readBytes = oRequest.prototype.arrayBuffer;
      /** Null for what is no text: nobody can be shown it. */
      const text = async body => { try { if (apply(isInstance, oDocument, [body])) return null; return body == null ? '' : apply(decode, decoder, [await apply(readAll, new oResponse(body), [])]); } catch { return null; } };
      const copy = body => {
        if (apply(isInstance, oFormData, [body])) {
          const same = new oFormData();
          apply(forEachField, body, [(value, key) => apply(appendField, same, [key, value])]);
          return same;
        }
        if (body instanceof oParams) return new oParams(body);
        if (body instanceof ArrayBuffer) return body.slice(0);
        if (ArrayBuffer.isView(body)) return new oBytes(body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength));
        // Everything else becomes text here, once: a page's own object could say something else the second time.
        return body == null || body instanceof oBlob || body instanceof oDocument ? body : string(body);
      };

      // fetch
      const sendFetch = async request => {
        const body = await text(await apply(readBytes, apply(cloneRequest, request, []), []));
        if (!await ask('fetch', apply(methodOf, request, []), apply(urlOf, request, []), body)) throw new oTypeError('Load failed');
        return apply(oFetch, w, [request]);
      };
      replace(w, 'fetch', function fetch(input, init) {
        let request;
        try { request = new oRequest(input, init); } catch (error) { return new oPromise((_, reject) => reject(error)); }
        return reads(apply(methodOf, request, [])) ? apply(oFetch, w, [request]) : sendFetch(request);
      });

      // XMLHttpRequest
      const XHR = w.XMLHttpRequest.prototype, { open: oOpen, send: oSend, abort: oAbort } = XHR, opened = new WeakMap();
      const infoOf = WeakMap.prototype.get, noteInfo = WeakMap.prototype.set;
      replace(XHR, 'open', function open(method, address, isAsync = true, ...rest) {
        const how = string(method), to = string(address), result = apply(oOpen, this, [how, to, isAsync, ...rest]);
        apply(noteInfo, opened, [this, { method: apply(upper, how, []), url: absolute(to), isAsync: !!isAsync, isOpen: true }]);
        return result;
      });
      replace(XHR, 'abort', function abort() { const info = apply(infoOf, opened, [this]); if (info) info.isOpen = false; return apply(oAbort, this, []); });
      replace(XHR, 'send', function send(body) {
        const info = apply(infoOf, opened, [this]);
        if (!info || reads(info.method)) return apply(oSend, this, [body]);
        if (!info.isAsync) {
          if (askNow(info.method, info.url) === '1') return apply(oSend, this, [body]);
          throw new oException('A network error occurred.', 'NetworkError');
        }
        const same = copy(body);
        after(after(text(same), shown => ask('xhr', info.method, info.url, shown)), allowed => {
          // Opened again since: this request is over, as it would be without Mference, and no yes is for the next one.
          if (!info.isOpen || apply(infoOf, opened, [this]) !== info) return;
          if (allowed) apply(oSend, this, [same]); else apply(oAbort, this, []);
        });
      });

      // sendBeacon always says it worked, as the real one does while a page closes.
      const nav = w.Navigator.prototype, oBeacon = nav.sendBeacon;
      if (oBeacon) replace(nav, 'sendBeacon', function sendBeacon(address, body) {
        const same = copy(body), url = absolute(address);
        after(after(text(same), shown => ask('beacon', 'POST', url, shown)), allowed => { if (allowed) apply(oBeacon, this, [url, same]); });
        return true;
      });

      // WebSocket: in the order they were sent.
      const socket = w.WebSocket.prototype, oSocketSend = socket.send, addressOf = getOwnPropertyDescriptor(socket, 'url').get, last = new WeakMap();
      replace(socket, 'send', function send(body) {
        const same = copy(body), before = apply(infoOf, last, [this]), url = apply(addressOf, this, []);
        const mine = after(text(same), shown => ask('socket', 'SEND', url, shown));
        const turn = allowed => { if (allowed) apply(oSocketSend, this, [same]); };
        apply(noteInfo, last, [this, before ? after(before, () => after(mine, turn)) : after(mine, turn)]);
      });

      // A worker has a fetch of its own that nothing here can reach. So what the page tells it is held,
      // through the worker, a broadcast channel or the other end of a port it was given.
      // Nobody is asked about a message, so only its first words are kept, and nothing is read through for them.
      const shownMessage = message => typeof message === 'string' ? start(message, 4000) : '[data]';
      const { port1: pp1, port2: pp2 } = getOwnPropertyDescriptors(w.MessageChannel.prototype), twins = new WeakMap(), oPortPost = w.MessagePort.prototype.postMessage;
      const holdPost = (target, original, kind) => replace(target, 'postMessage', function postMessage(message, options) {
        const ports = isArray(options) ? options : options?.transfer;
        for (let i = 0; i < (ports?.length ?? 0); i++) { const twin = apply(infoOf, twins, [ports[i]]); if (twin) holdPost(twin, oPortPost, 'port'); }
        // As it is now, with what it hands over: the page may use both again before the answer is here.
        const same = ports?.length ? oClone({ message, ports: [...ports] }, { transfer: [...ports] }) : { message: oClone(message) };
        after(ask(kind, 'MESSAGE', location.href, shownMessage(same.message)), allowed => { if (allowed) apply(original, this, same.ports ? [same.message, same.ports] : [same.message]); });
      });
      replace(w, 'MessageChannel', new Proxy(w.MessageChannel, { construct(type, values, target) {
        const channel = construct(type, values, target), one = apply(pp1.get, channel, []), two = apply(pp2.get, channel, []);
        apply(noteInfo, twins, [one, two]); apply(noteInfo, twins, [two, one]);
        return channel;
      } }));
      if (w.Worker) {
        holdPost(w.Worker.prototype, w.Worker.prototype.postMessage, 'worker');
        // Its code can carry what was typed, when the page wrote the code itself.
        replace(w, 'Worker', new Proxy(w.Worker, { construct(type, values, target) {
          const address = absolute(values[0]);
          if ((apply(starts, address, ['blob:']) || apply(starts, address, ['data:'])) && askNow('START', address) === '0')
            throw new oException('Not allowed.', 'SecurityError');
          return construct(type, values, target);
        } }));
      }
      if (w.BroadcastChannel) holdPost(w.BroadcastChannel.prototype, w.BroadcastChannel.prototype.postMessage, 'broadcast');

      // Ways out that no script can hold. Sites must already work without them.
      for (const key of ['WebTransport', 'RTCPeerConnection', 'webkitRTCPeerConnection', 'SharedWorker']) delete w[key];
      delete nav.serviceWorker;
    })();
    """#
}
