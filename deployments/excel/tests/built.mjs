import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { build } from "../scripts/build-site.mjs";

// The built site, made once per test file, under the address it has on GitHub.
let made;
export const built = () => made ??= (async () => {
  const root = await mkdtemp(path.join(tmpdir(), "food-optimizer-site-"));
  await build(path.join(root, "food_opt"));
  return { root: root + path.sep, under: "food_opt/excel/" };
})();
