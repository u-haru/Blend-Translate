// Which tokens go into the next forward step. Pure logic (no GPU), so it can be unit-tested.
//
// Each step processes up to `maxBatch` tokens from up to `slots` sequences at once: every sequence
// that is generating contributes its newest token (decode), and the remaining room is filled with
// prompt tokens of sequences still being prefilled, in slot order (a 60-token prompt fits in one
// step). Logits are needed only for decode tokens and for the last token of a finished prompt.

export type Seq = {
  prompt: number[]; // token ids incl. BOS
  out: number[]; // generated ids
  fed: number; // prompt tokens already in the KV cache
  maxTokens: number;
};

export type Row = { slot: number; token: number; pos: number; logits: boolean };

export function planStep(slots: (Seq | null)[], maxBatch: number): Row[] {
  const rows: Row[] = [];
  // decode first: one token per generating sequence
  slots.forEach((s, slot) => {
    if (s && s.fed === s.prompt.length && s.out.length > 0) {
      const pos = s.prompt.length + s.out.length - 1;
      rows.push({ slot, token: s.out[s.out.length - 1], pos, logits: true });
    }
  });
  // then prompt tokens, in slot order
  slots.forEach((s, slot) => {
    if (!s || s.fed >= s.prompt.length) return;
    const n = Math.min(s.prompt.length - s.fed, maxBatch - rows.length);
    for (let i = 0; i < n; i++) {
      const pos = s.fed + i;
      rows.push({ slot, token: s.prompt[pos], pos, logits: pos === s.prompt.length - 1 });
    }
  });
  return rows;
}

// Applies a step's results: advances prompts, appends sampled ids. Returns the slots that finished.
export function applyStep(slots: (Seq | null)[], rows: Row[], ids: number[], isEog: (id: number) => boolean): number[] {
  const done: number[] = [];
  let k = 0;
  for (const r of rows) {
    const s = slots[r.slot]!;
    if (r.pos < s.prompt.length) s.fed = r.pos + 1;
    if (!r.logits) continue;
    const id = ids[k++];
    if (isEog(id)) done.push(r.slot);
    else {
      s.out.push(id);
      if (s.out.length >= s.maxTokens) done.push(r.slot);
    }
  }
  return done;
}
