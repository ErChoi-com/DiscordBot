// CLI over the same tools: node netautomate/src/cli.ts <tool> [args...]
//   node netautomate/src/cli.ts open_page https://jobs.lever.co/x/y/apply
//   node netautomate/src/cli.ts set_field f0_3 "Ernest"
//   node netautomate/src/cli.ts set_fields '{"f0_1":"Ernest","f0_2":"Choi"}'
import { compact, TOOLS } from "./tools.ts";

const [name, ...rest] = process.argv.slice(2);
const tool = TOOLS.find((t) => t.name === name);
if (!tool) {
  console.log("tools:\n" + TOOLS.map((t) => `  ${t.name} ${t.positional.map((p) => `<${p}>`).join(" ")}`).join("\n"));
  process.exit(name ? 2 : 0);
}
const args: Record<string, unknown> = {};
tool.positional.forEach((key, i) => {
  if (rest[i] !== undefined) args[key] = rest[i];
});
try {
  const result = await tool.run(args);
  const image = (result as { image?: { base64: string; url: string } } | null)?.image;
  console.log(image ? `(image, ${image.base64.length} base64 chars; pass a path to save it) url: ${image.url}` : compact(result));
  process.exit(0);
} catch (e) {
  console.log(`error: ${(e as Error).message}`);
  process.exit(1);
}
