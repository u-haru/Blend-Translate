// Worker of the CPU reference's thread pool: runs the items of each job it is sent (grabbing them
// from the shared counter ctl[1]), then bumps ctl[0] and wakes the main thread. ctl[2] = 1 on error.
import { run, type Job } from './kernels';

declare const self: Worker;

self.onmessage = (e: MessageEvent<{ job: Job; ctl: Int32Array }>) => {
  const { job, ctl } = e.data;
  try {
    run(job, () => Atomics.add(ctl, 1, 1));
  } catch (err) {
    console.error('ref worker:', err);
    Atomics.store(ctl, 2, 1);
  }
  Atomics.add(ctl, 0, 1);
  Atomics.notify(ctl, 0);
};
