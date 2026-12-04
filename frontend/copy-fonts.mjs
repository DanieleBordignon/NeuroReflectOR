// Copia i font (solo subset latin e latin-ext, formato woff2) da @fontsource in static/fonts
// e genera static/css/fonts.css, così la plancia funziona anche senza accesso a internet.
import { readFileSync, writeFileSync, mkdirSync, copyFileSync } from "node:fs";
import { join } from "node:path";

const FONTS = [
  ["inter", ["400", "500", "600", "700"]],
  ["jetbrains-mono", ["400", "500", "600", "700"]],
  ["newsreader", ["400", "500", "600", "700", "400-italic"]],
];
const SUBSETS = ["latin", "latin-ext"];
const STATIC_DIR = join(import.meta.dirname, "..", "static");
const FONTS_DIR = join(STATIC_DIR, "fonts");

mkdirSync(FONTS_DIR, { recursive: true });
mkdirSync(join(STATIC_DIR, "css"), { recursive: true });

const blocks = [];
for (const [pkg, variants] of FONTS) {
  const pkgDir = join(import.meta.dirname, "node_modules", "@fontsource", pkg);
  for (const variant of variants) {
    const css = readFileSync(join(pkgDir, `${variant}.css`), "utf8");
    for (const block of css.split(/(?=\/\* )/)) {
      const name = block.match(/^\/\* (\S+) \*\//)?.[1];
      if (!name || !SUBSETS.some((s) => name === `${pkg}-${s}-${name.split("-").slice(-2).join("-")}`)) continue;
      const file = `${name}.woff2`;
      copyFileSync(join(pkgDir, "files", file), join(FONTS_DIR, file));
      blocks.push(block.replace(/src: [^;]+;/, `src: url(../fonts/${file}) format('woff2');`).trim());
    }
  }
}

writeFileSync(join(STATIC_DIR, "css", "fonts.css"), blocks.join("\n\n") + "\n");
console.log(`fonts.css: ${blocks.length} @font-face`);
