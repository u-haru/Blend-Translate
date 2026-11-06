// PLaMo 3 tokenizer, a port of llama.cpp (commit 5aeac37) `src/llama-vocab.cpp`:
// LLAMA_VOCAB_TYPE_PLAMO3 = `llm_tokenizer_plamo2` with pre_segment = true, preceded by
// `tokenizer_st_partition` (special tokens split out of the text when parse_special is set).
// Produces the same ids as `llama_tokenize(vocab, text, add_special, parse_special)`.

// GGUF token types (llama.h LLAMA_TOKEN_TYPE_*).
const TYPE_UNKNOWN = 2, TYPE_CONTROL = 3, TYPE_USER_DEFINED = 4, TYPE_BYTE = 6;

const INVALID_SCORE = -20000000;
const UNKNOWN_SCORE = -10000000;
const BOUNDARY = 0xee00; // private-use segment boundary marker: splits segments, never emitted

// llama.cpp `unicode_cpt_flags_from_cpt(c).is_whitespace` (unicode_ranges_whitespace).
function isWhitespace(c: number): boolean {
  return (c >= 0x09 && c <= 0x0d) || c === 0x20 || c === 0x85 || c === 0xa0 || c === 0x1680 ||
    (c >= 0x2000 && c <= 0x200a) || c === 0x2028 || c === 0x2029 || c === 0x202f || c === 0x205f ||
    c === 0x3000;
}

// std::round (half away from zero)
const roundAway = (x: number) => (x < 0 ? -Math.round(-x) : Math.round(x));

type Fragment = string | number; // raw text or a special token id

const PLAMO_PREFIX = [0x3c, 0x7c, 0x70, 0x6c, 0x61, 0x6d, 0x6f, 0x3a]; // "<|plamo:"

export class Tokenizer {
  readonly bos: number;
  readonly eos: number;
  readonly nVocab: number;
  // keep a leading U+FEFF (the default decoder strips it); invalid bytes become U+FFFD
  private readonly utf8 = new TextDecoder('utf-8', { ignoreBOM: true });
  private readonly pieces: Uint8Array[];
  private readonly eog: Set<number>;
  // special tokens (control / user-defined / unknown) in partition order: longest text first
  private readonly specials: { id: number; text: string }[];
  private readonly userDefined = new Set<number>(); // still split out when parseSpecial is false
  private readonly byteTokens: Int32Array; // byte value -> <0xNN> token id
  // Trie over the code points of every non-byte token, in CSR form: node n's children are
  // childCp/childNode[childStart[n] .. childStart[n + 1]), sorted by code point.
  private readonly childStart: Int32Array;
  private readonly childCp: Int32Array;
  private readonly childNode: Int32Array;
  private readonly nodeToken: Int32Array; // token id ending at node, or -1
  private readonly nodeScore: Int32Array; // round(score * 1e4), or INVALID_SCORE

  private constructor(meta: Record<string, unknown>) {
    const tokens = meta['tokenizer.ggml.tokens'] as string[];
    const scores = meta['tokenizer.ggml.scores'] as number[] | undefined;
    const types = meta['tokenizer.ggml.token_type'] as number[] | undefined;
    if (!Array.isArray(tokens)) throw new Error('GGUF has no tokenizer.ggml.tokens');
    const model = meta['tokenizer.ggml.model'];
    if (model !== 'plamo3') throw new Error(`unsupported tokenizer model ${String(model)} (expected plamo3)`);
    const n = tokens.length;
    this.nVocab = n;
    const type = (id: number) => types?.[id] ?? 1;
    const num = (k: string, d: number) => (typeof meta[k] === 'number' ? (meta[k] as number) : d);

    // llama.cpp defaults for plamo2/3, overridden by the GGUF
    this.bos = num('tokenizer.ggml.bos_token_id', 1);
    this.eos = num('tokenizer.ggml.eos_token_id', 2);
    const eot = num('tokenizer.ggml.eot_token_id', -1);
    const eom = num('tokenizer.ggml.eom_token_id', -1);

    const enc = new TextEncoder();
    const textToId = new Map<string, number>();
    tokens.forEach((t, i) => textToId.set(t, i));

    // End-of-generation set, as llama_vocab::impl::load builds it: fim_sep
    // ("<|plamo:file_separator|>"), the EOG-looking texts, then eos/eot/eom. "</s>" is dropped
    // again (and stays a normal token) because "<|plamo:eos|>" is in the set.
    const eog = new Set<number>();
    const fimSep = textToId.get('<|plamo:file_separator|>') ?? textToId.get('<|file_sep|>');
    if (fimSep !== undefined) eog.add(fimSep);
    const eogTexts = ['<|eot_id|>', '<|eot|>', '<|im_end|>', '<|end|>', '<|return|>', '<|call|>', '<|flush|>',
      '<|calls|>', '<end_of_turn>', '<|endoftext|>', '</s>', '<|eom_id|>', '<EOT>', '_<EOT>', '[EOT]', '[EOS]',
      '<|end_of_text|>', '<end_of_utterance>', '<eos>', '<turn|>', '<|tool_response>', '<｜end▁of▁sentence｜>',
      '[e~[', '<|ifm|im_end|>'];
    const controlOverride = new Set<number>(); // non-control tokens llama.cpp promotes to CONTROL
    for (const t of eogTexts) {
      const id = textToId.get(t);
      if (id !== undefined) { eog.add(id); controlOverride.add(id); }
    }
    for (const id of [this.eos, eot, eom]) if (id >= 0) eog.add(id);
    const sId = textToId.get('</s>');
    if (sId !== undefined && eog.has(sId) && [...eog].some((id) => tokens[id] === '<|tool_response>' || tokens[id] === '<|plamo:eos|>')) {
      eog.delete(sId);
      controlOverride.delete(sId); // attr reset to NORMAL
    }
    this.eog = eog;

    // Special-token cache: CONTROL | USER_DEFINED | UNKNOWN, sorted by byte length descending
    // (std::sort, not stable in llama.cpp; ties are broken by id here).
    const specials: { id: number; text: string; len: number }[] = [];
    for (let id = 0; id < n; id++) {
      const ty = type(id);
      if (ty === TYPE_CONTROL || ty === TYPE_USER_DEFINED || ty === TYPE_UNKNOWN || controlOverride.has(id)) {
        if (ty === TYPE_USER_DEFINED) this.userDefined.add(id);
        if (tokens[id].length > 0) specials.push({ id, text: tokens[id], len: enc.encode(tokens[id]).length });
      }
    }
    specials.sort((a, b) => b.len - a.len || a.id - b.id);
    this.specials = specials.map(({ id, text }) => ({ id, text }));

    // Pieces (token_to_piece with special = true): byte tokens -> 1 byte, others -> their text.
    this.byteTokens = new Int32Array(256).fill(-1);
    this.pieces = new Array(n);
    for (let id = 0; id < n; id++) {
      const t = tokens[id];
      const m = type(id) === TYPE_BYTE ? /^<0x([0-9A-Fa-f]{2})>$/.exec(t) : null;
      if (m) {
        const b = parseInt(m[1], 16);
        this.pieces[id] = Uint8Array.of(b);
        this.byteTokens[b] = id;
      } else {
        this.pieces[id] = enc.encode(t);
      }
    }
    for (let b = 0; b < 256; b++) if (this.byteTokens[b] < 0) throw new Error(`byte token <0x${b.toString(16)}> missing`);

    // Trie of all non-byte tokens (control tokens included, like llama.cpp's table).
    const edges = new Map<number, number>(); // node * 0x110000 + cp -> child
    const tokOf: number[] = [-1];
    for (let id = 0; id < n; id++) {
      if (type(id) === TYPE_BYTE) continue;
      let node = 0;
      for (const ch of tokens[id]) {
        const key = node * 0x110000 + ch.codePointAt(0)!;
        let next = edges.get(key);
        if (next === undefined) {
          next = tokOf.length;
          tokOf.push(-1);
          edges.set(key, next);
        }
        node = next;
      }
      if (node !== 0) tokOf[node] = id;
    }
    const nNodes = tokOf.length;
    const keys = Float64Array.from(edges.keys()).sort();
    this.childStart = new Int32Array(nNodes + 1);
    this.childCp = new Int32Array(keys.length);
    this.childNode = new Int32Array(keys.length);
    for (let i = 0; i < keys.length; i++) {
      const parent = Math.floor(keys[i] / 0x110000);
      this.childStart[parent + 1]++;
      this.childCp[i] = keys[i] - parent * 0x110000;
      this.childNode[i] = edges.get(keys[i])!;
    }
    for (let i = 0; i < nNodes; i++) this.childStart[i + 1] += this.childStart[i];
    this.nodeToken = Int32Array.from(tokOf);
    this.nodeScore = new Int32Array(nNodes).fill(INVALID_SCORE);
    for (let node = 1; node < nNodes; node++) {
      const id = tokOf[node];
      if (id < 0) continue;
      const s = scores?.[id] ?? 0;
      this.nodeScore[node] = Number.isFinite(s) ? roundAway(s * 1e4) : INVALID_SCORE;
    }
  }

  static fromGguf(meta: Record<string, unknown>): Tokenizer {
    return new Tokenizer(meta);
  }

  isEog(id: number): boolean {
    return this.eog.has(id);
  }

  piece(id: number): Uint8Array {
    const p = this.pieces[id];
    if (!p) throw new RangeError(`token id ${id} out of range`);
    return p;
  }

  decode(ids: number[]): string {
    let len = 0;
    for (const id of ids) len += this.piece(id).length;
    const out = new Uint8Array(len);
    let o = 0;
    for (const id of ids) {
      const p = this.pieces[id];
      out.set(p, o);
      o += p.length;
    }
    return this.utf8.decode(out);
  }

  encode(text: string, opts: { addBos?: boolean; parseSpecial?: boolean } = {}): number[] {
    const { addBos = false, parseSpecial = true } = opts;
    // llama.cpp sees UTF-8 bytes; lone surrogates become U+FFFD exactly as TextEncoder would.
    text = text.toWellFormed();
    const out: number[] = [];
    if (addBos) out.push(this.bos);
    if (text.length === 0) return out;
    for (const f of this.partition(text, parseSpecial)) {
      if (typeof f === 'number') out.push(f);
      else this.encodeSegmented(f, out);
    }
    return out;
  }

  // tokenizer_st_partition: split raw text on special tokens (longest first). With parseSpecial
  // false, control and unknown tokens are not split out (user-defined ones still would be).
  private partition(text: string, parseSpecial: boolean): Fragment[] {
    let frags: Fragment[] = [text];
    for (const { id, text: st } of this.specials) {
      if (!parseSpecial && !this.userDefined.has(id)) continue;
      let next: Fragment[] | null = null;
      for (let k = 0; k < frags.length; k++) {
        const f = frags[k];
        if (typeof f !== 'string' || f.indexOf(st) < 0) {
          next?.push(f);
          continue;
        }
        next ??= frags.slice(0, k);
        let from = 0;
        for (let m = f.indexOf(st); m >= 0; m = f.indexOf(st, from)) {
          if (m > from) next.push(f.slice(from, m));
          next.push(id);
          from = m + st.length;
        }
        if (from < f.length) next.push(f.slice(from));
      }
      if (next) frags = next;
    }
    return frags;
  }


  // llm_tokenizer_plamo2::encode with pre_segment = true.
  private encodeSegmented(text: string, out: number[]): void {
    const cps: number[] = [];
    for (let i = 0; i < text.length; i++) {
      const c = text.codePointAt(i)!;
      cps.push(c);
      if (c > 0xffff) i++;
    }
    const n = cps.length;
    const cut = new Uint8Array(n + 1);

    // pass 1: <|plamo:...|> (body of at most 64 code points without '|' or whitespace)
    const pl = PLAMO_PREFIX.length;
    for (let i = 0; i + pl <= n;) {
      let ok = true;
      for (let k = 0; k < pl; k++) if (cps[i + k] !== PLAMO_PREFIX[k]) { ok = false; break; }
      if (!ok) { i++; continue; }
      let j = i + pl;
      while (j < n && j - (i + pl) < 64 && cps[j] !== 0x7c && (cps[j] < 0x1c || cps[j] > 0x1f) && !isWhitespace(cps[j])) j++;
      if (j + 1 < n && cps[j] === 0x7c && cps[j + 1] === 0x3e) {
        cut[i] = 1;
        cut[j + 2] = 1;
        i = j + 2;
      } else {
        i++;
      }
    }

    // pass 2: runs of >= 4 repeated characters (except '\n') and >= 2 spaces become their own segments
    for (let i = 0; i < n;) {
      const c = cps[i];
      let run = 1;
      while (i + run < n && cps[i + run] === c && !cut[i + run]) run++;
      if ((c !== 0x0a && run >= 4) || (c === 0x20 && run >= 2)) {
        cut[i] = 1;
        cut[i + run] = 1;
      }
      i += run;
    }

    let segStart = 0;
    for (let segEnd = 0; segEnd <= n; segEnd++) {
      const isBoundary = segEnd < n && cps[segEnd] === BOUNDARY;
      if (segEnd === n || cut[segEnd] || isBoundary) {
        if (segStart < segEnd) this.encodeCpts(cps, segStart, segEnd, out);
        segStart = segEnd + (isBoundary ? 1 : 0);
      }
    }
  }

  // llm_tokenizer_plamo2::encode_cpts: Viterbi over token scores, ties going to the longer token;
  // characters no token covers cost UNKNOWN_SCORE and fall back to UTF-8 byte tokens.
  private encodeCpts(cps: number[], start: number, end: number, out: number[]): void {
    const len = end - start;
    const best = new Float64Array(len + 1).fill(Infinity);
    best[len] = 0;
    const pathLen = new Int32Array(len);
    const pathTok = new Int32Array(len);
    const { childStart, childCp, childNode, nodeToken, nodeScore } = this;
    // candidates at one position, longest first
    const candLen: number[] = [], candNode: number[] = [];
    for (let i = len - 1; i >= 0; i--) {
      candLen.length = 0;
      candNode.length = 0;
      let node = 0;
      for (let k = i; k < len; k++) {
        const c = cps[start + k];
        let lo = childStart[node], hi = childStart[node + 1] - 1, found = -1;
        while (lo <= hi) {
          const mid = (lo + hi) >> 1, v = childCp[mid];
          if (v === c) { found = mid; break; }
          if (v < c) lo = mid + 1; else hi = mid - 1;
        }
        if (found < 0) break;
        node = childNode[found];
        if (nodeToken[node] >= 0) { candLen.push(k - i + 1); candNode.push(node); }
      }
      let bs = Infinity, bl = 1, bt = -1;
      // longest first, so the strict '<' keeps the longest of equal-score candidates
      for (let idx = candLen.length - 1; idx >= 0; idx--) {
        const score = nodeScore[candNode[idx]];
        if (score <= INVALID_SCORE) continue;
        const s = best[i + candLen[idx]] - score;
        if (s < bs) { bs = s; bl = candLen[idx]; bt = nodeToken[candNode[idx]]; }
      }
      const su = best[i + 1] - UNKNOWN_SCORE;
      if (su < bs) { bs = su; bl = 1; bt = -1; }
      best[i] = bs;
      pathLen[i] = bl;
      pathTok[i] = bt;
    }
    for (let pos = 0; pos < len; pos += pathLen[pos]) {
      if (pathTok[pos] >= 0) {
        out.push(pathTok[pos]);
        continue;
      }
      const c = cps[start + pos];
      if (c < 0x80) out.push(this.byteTokens[c]);
      else if (c < 0x800) out.push(this.byteTokens[0xc0 | (c >> 6)], this.byteTokens[0x80 | (c & 0x3f)]);
      else if (c < 0x10000) out.push(this.byteTokens[0xe0 | (c >> 12)], this.byteTokens[0x80 | ((c >> 6) & 0x3f)], this.byteTokens[0x80 | (c & 0x3f)]);
      else out.push(this.byteTokens[0xf0 | (c >> 18)], this.byteTokens[0x80 | ((c >> 12) & 0x3f)], this.byteTokens[0x80 | ((c >> 6) & 0x3f)], this.byteTokens[0x80 | (c & 0x3f)]);
    }
  }
}
