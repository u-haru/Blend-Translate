// Firefox: the background page (manifest background.scripts; Chrome uses sw.ts instead) hosts the
// model itself.
import { setupBackground } from './background';
import { dropTab, startHost } from './host';

setupBackground(async () => startHost(), dropTab);
