// MCP server: the netautomate tools over stdio (mcp__netautomate__*).
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { compact, TOOLS } from "./tools.ts";

const server = new McpServer(
  { name: "netautomate", version: "0.1.0" },
  {
    instructions:
      "Fill and submit job applications in one shared, visible Chrome window. Flow: about_me -> open_page -> " +
      "(click 'Apply' if needed) -> list_fields -> set_fields -> upload_file -> list_fields to check required " +
      "fields -> submit_application -> page_text to confirm. Answer from about_me; for anything it does not " +
      "cover, use judgement and what the posting asks for, truthfully. When a form tool fails or misses something, " +
      "look for yourself: snapshot (accessibility tree with refs), screenshot (see it), html/evaluate (the DOM), " +
      "list_frames, then act on refs or selectors. Never type a password, create an account, or solve a CAPTCHA: " +
      "stop and report those.",
  },
);

for (const tool of TOOLS) {
  server.registerTool(tool.name, { description: tool.description, inputSchema: tool.args }, async (args: Record<string, unknown>) => {
    try {
      const result = await tool.run(args ?? {});
      const image = (result as { image?: { base64: string; url: string } } | null)?.image;
      if (image) {
        return { content: [{ type: "image" as const, data: image.base64, mimeType: "image/jpeg" },
          { type: "text" as const, text: `url: ${image.url}` }] };
      }
      return { content: [{ type: "text" as const, text: compact(result) }] };
    } catch (e) {
      return { content: [{ type: "text" as const, text: `error: ${(e as Error).message}` }], isError: true };
    }
  });
}

await server.connect(new StdioServerTransport());
