#!/usr/bin/env node
/**
 * Node.js entry point and runner for the JobBot MCP server.
 * 
 * Enables running the MCP server with:
 *   node scripts/mcp_server.cjs               # Standard MCP stdio transport (for Claude Desktop, Cursor, etc.)
 *   node scripts/mcp_server.cjs --selftest    # Run selftests across all 45 tools
 *   node scripts/mcp_server.cjs list-tools    # List all available MCP tools
 *   node scripts/mcp_server.cjs call <name>   # Call a specific tool with optional JSON arguments
 * 
 * Works with zero npm dependencies using native Node.js runtime.
 */

const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const REPO_ROOT = path.resolve(__dirname, '..');
const PY_SCRIPT = path.join(__dirname, 'mcp_server.py');

/**
 * Automatically locate the appropriate Python interpreter with the MCP SDK.
 */
function findPython() {
  if (process.env.PYTHON_PATH && fs.existsSync(process.env.PYTHON_PATH)) {
    return process.env.PYTHON_PATH;
  }

  const candidates = [
    // rebuilt_app venv (Windows)
    path.join(REPO_ROOT, '.venv', 'Scripts', 'python.exe'),
    // rebuilt_app venv (Linux/macOS)
    path.join(REPO_ROOT, '.venv', 'bin', 'python'),
    // parent venv (Windows)
    path.join(REPO_ROOT, '..', '.venv', 'Scripts', 'python.exe'),
    // parent venv (Linux/macOS)
    path.join(REPO_ROOT, '..', '.venv', 'bin', 'python'),
  ];

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  // Fallback to system python
  return process.platform === 'win32' ? 'python' : 'python3';
}

/**
 * Handle direct tool call or list-tools via JSON-RPC over stdio with the Python engine.
 */
function sendJsonRpc(method, params, callback) {
  const pythonBin = findPython();
  const child = spawn(pythonBin, [PY_SCRIPT], {
    cwd: REPO_ROOT,
    stdio: ['pipe', 'pipe', 'inherit'],
    env: { ...process.env, PYTHONUNBUFFERED: '1' }
  });

  let buffer = '';
  let idCounter = 1;

  child.stdout.on('data', (chunk) => {
    buffer += chunk.toString();
    const lines = buffer.split('\n');
    buffer = lines.pop(); // keep partial line

    for (const line of lines) {
      if (!line.trim()) continue;
      try {
        const msg = JSON.parse(line);
        if (msg.id === 1) {
          // Initialize response received, send notification
          child.stdin.write(JSON.stringify({
            jsonrpc: '2.0',
            method: 'notifications/initialized'
          }) + '\n');

          // Send requested method
          child.stdin.write(JSON.stringify({
            jsonrpc: '2.0',
            id: ++idCounter,
            method: method,
            params: params || {}
          }) + '\n');
        } else if (msg.id === idCounter) {
          callback(null, msg.result || msg.error);
          child.kill();
        }
      } catch (err) {
        // Non-JSON or log line, ignore
      }
    }
  });

  child.on('error', (err) => callback(err));

  // Send initialize request
  child.stdin.write(JSON.stringify({
    jsonrpc: '2.0',
    id: 1,
    method: 'initialize',
    params: {
      protocolVersion: '2024-11-05',
      capabilities: {},
      clientInfo: { name: 'mcp-node-cli', version: '1.0.0' }
    }
  }) + '\n');
}

function main() {
  const args = process.argv.slice(2);
  const command = args[0] ? args[0].toLowerCase() : '';

  // 1. Selftest command
  if (command === '--selftest' || command === 'selftest' || command === 'test') {
    const pythonBin = findPython();
    const child = spawn(pythonBin, [PY_SCRIPT, '--selftest'], {
      cwd: REPO_ROOT,
      stdio: 'inherit'
    });
    child.on('close', (code) => process.exit(code || 0));
    return;
  }

  // 2. List tools command
  if (command === 'list-tools' || command === 'tools') {
    sendJsonRpc('tools/list', {}, (err, result) => {
      if (err) {
        console.error('Error listing tools:', err);
        process.exit(1);
      }
      const tools = result && result.tools ? result.tools : result;
      console.log(JSON.stringify(tools, null, 2));
      process.exit(0);
    });
    return;
  }

  // 3. Call tool command
  if (command === 'call') {
    const toolName = args[1];
    if (!toolName) {
      console.error('Usage: node scripts/mcp_server.cjs call <tool_name> [json_arguments]');
      process.exit(1);
    }
    let toolArgs = {};
    const rawArgs = args.slice(2).join(' ').trim();
    if (rawArgs) {
      try {
        toolArgs = JSON.parse(rawArgs);
      } catch (e) {
        if (rawArgs.includes('=')) {
          const matches = rawArgs.match(/(\w+)=([^"'\s]+|"[^"]*"|'[^']*')/g);
          if (matches) {
            toolArgs = {};
            for (const m of matches) {
              const eq = m.indexOf('=');
              const k = m.slice(0, eq).trim();
              let v = m.slice(eq + 1).trim();
              if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
                v = v.slice(1, -1);
              }
              toolArgs[k] = v;
            }
          } else {
            console.error('Invalid arguments format:', rawArgs);
            process.exit(1);
          }
        } else {
          console.error('Invalid JSON arguments:', rawArgs);
          process.exit(1);
        }
      }
    }
    sendJsonRpc('tools/call', { name: toolName, arguments: toolArgs }, (err, result) => {
      if (err) {
        console.error(`Error calling ${toolName}:`, err);
        process.exit(1);
      }
      if (result && result.content) {
        for (const item of result.content) {
          console.log(item.text || item);
        }
      } else {
        console.log(JSON.stringify(result, null, 2));
      }
      process.exit(0);
    });
    return;
  }

  // 4. Default: Stdio mode for MCP client
  const pythonBin = findPython();
  const child = spawn(pythonBin, [PY_SCRIPT], {
    cwd: REPO_ROOT,
    stdio: ['inherit', 'inherit', 'inherit']
  });

  child.on('error', (err) => {
    console.error(`[mcp-node] Failed to spawn Python interpreter '${pythonBin}':`, err.message);
    process.exit(1);
  });

  child.on('close', (code) => {
    process.exit(code || 0);
  });

  process.on('SIGINT', () => child.kill('SIGINT'));
  process.on('SIGTERM', () => child.kill('SIGTERM'));
}

main();
