// bun engine/test/scheduler.test.ts
import { applyStep, planStep, type Seq } from '../scheduler';

let fails = 0;
const eq = (a: unknown, b: unknown, msg: string) => {
  const ok = JSON.stringify(a) === JSON.stringify(b);
  if (!ok) fails++, console.log(`FAIL ${msg}\n  got  ${JSON.stringify(a)}\n  want ${JSON.stringify(b)}`);
};
const seq = (n: number, maxTokens = 3): Seq => ({ prompt: Array.from({ length: n }, (_, i) => 100 + i), out: [], fed: 0, maxTokens });
const eog = (id: number) => id === 1;

// one short prompt: whole prompt in one step, logits on its last token
{
  const slots: (Seq | null)[] = [seq(3), null];
  const rows = planStep(slots, 64);
  eq(rows.map((r) => [r.slot, r.token, r.pos, r.logits]), [[0, 100, 0, false], [0, 101, 1, false], [0, 102, 2, true]], 'prefill');
  eq(applyStep(slots, rows, [7], eog), [], 'not done');
  eq(slots[0]!.out, [7], 'first token');
  const r2 = planStep(slots, 64);
  eq(r2.map((r) => [r.slot, r.token, r.pos, r.logits]), [[0, 7, 3, true]], 'decode feeds the new token at the next position');
  applyStep(slots, r2, [8], eog);
  const r3 = planStep(slots, 64);
  eq(applyStep(slots, r3, [9], eog), [0], 'maxTokens reached');
  eq(slots[0]!.out, [7, 8, 9], 'outputs');
}

// a long prompt split over steps, decode of another sequence goes first
{
  const slots: (Seq | null)[] = [seq(2, 10), seq(10)];
  let rows = planStep(slots, 4);
  eq(rows.map((r) => [r.slot, r.pos]), [[0, 0], [0, 1], [1, 0], [1, 1]], 'fill in slot order');
  applyStep(slots, rows, [50], eog);
  rows = planStep(slots, 4);
  eq(rows.map((r) => [r.slot, r.pos, r.logits]), [[0, 2, true], [1, 2, false], [1, 3, false], [1, 4, false]], 'decode first, then prefill continues');
  applyStep(slots, rows, [1], eog);
  eq(slots[0]!.out, [50], 'EOS not appended');
}

// EOS on the very first token
{
  const slots: (Seq | null)[] = [seq(1)];
  const rows = planStep(slots, 8);
  eq(applyStep(slots, rows, [1], eog), [0], 'immediate EOS finishes');
}

console.log(fails ? `${fails} failures` : 'scheduler: all passed');
process.exit(fails ? 1 : 0);
