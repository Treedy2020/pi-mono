/**
 * Reproduction script: GPT-5 empty reasoning summary causes 400 on replay.
 *
 * GPT-5 models intermittently return reasoning items with encrypted_content
 * but empty summary (summary: []). The encrypted_content in these items
 * appears to be invalid — replaying them causes 400 errors. Therefore the
 * reasoning item must be excluded from replay, but its paired fc_xxx IDs
 * on function_calls must also be stripped to avoid pairing validation errors.
 *
 * This script demonstrates the mechanism deterministically:
 * - Step 2: removing reasoning while keeping fc_xxx IDs → 400
 * - Step 3: removing reasoning AND stripping fc_xxx IDs → OK (the fix)
 *
 * Usage:
 *   AZURE_OPENAI_API_KEY=xxx AZURE_OPENAI_BASE_URL=https://xxx.openai.azure.com/openai/v1 \
 *     npx tsx packages/ai/scripts/repro-empty-reasoning-summary.ts
 *
 * Or with OpenAI directly:
 *   OPENAI_API_KEY=xxx npx tsx packages/ai/scripts/repro-empty-reasoning-summary.ts --openai
 */
import OpenAI, { AzureOpenAI } from "openai";

const useOpenAI = process.argv.includes("--openai");

function createClient() {
	if (useOpenAI) {
		return new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
	}
	return new AzureOpenAI({
		apiKey: process.env.AZURE_OPENAI_API_KEY,
		apiVersion: "v1",
		baseURL: process.env.AZURE_OPENAI_BASE_URL,
	});
}

const client = createClient();
const MODEL = "gpt-5.3-codex";
const TOOLS: OpenAI.Responses.Tool[] = [
	{
		type: "function",
		name: "read",
		description: "Read a file",
		parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] },
		strict: false,
	},
];

async function streamAndCollectItems(input: OpenAI.Responses.ResponseInput) {
	const stream = await client.responses.create({
		model: MODEL,
		input,
		stream: true,
		tools: TOOLS,
		reasoning: { effort: "medium", summary: "auto" },
		include: ["reasoning.encrypted_content"],
	});
	const items: OpenAI.Responses.ResponseOutputItem[] = [];
	for await (const event of stream) {
		if (event.type === "response.output_item.done") {
			items.push(event.item);
		}
	}
	return items;
}

async function main() {
	console.log("=== Step 1: Get a response with reasoning + tool calls ===\n");

	const items = await streamAndCollectItems([
		{ role: "developer", content: "You are a coding assistant. Use the read tool. Read multiple files in parallel." },
		{ role: "user", content: [{ type: "input_text", text: "hi, check README.md, package.json, and tsconfig.json" }] },
	]);

	const reasoningItems = items.filter((i) => i.type === "reasoning");
	const funcCalls = items.filter((i) => i.type === "function_call") as OpenAI.Responses.ResponseFunctionToolCall[];

	console.log(`Received ${items.length} items: ${reasoningItems.length} reasoning, ${funcCalls.length} function_calls`);
	for (const r of reasoningItems) {
		console.log(`  reasoning: id=${r.id}, summary_count=${r.summary?.length ?? 0}`);
	}
	for (const fc of funcCalls) {
		console.log(`  function_call: id=${fc.id}, call_id=${fc.call_id}`);
	}

	if (funcCalls.length === 0) {
		console.log("\nNo function calls received. Try again.");
		return;
	}

	const toolResults = funcCalls.map((fc) => ({
		type: "function_call_output" as const,
		call_id: fc.call_id,
		output: "file content here",
	}));

	// Step 2: Simulate what pi does when reasoning has empty summary.
	// pi's transformMessages drops empty thinking blocks entirely, so the
	// reasoning item is removed from replay. But function_calls keep their
	// fc_xxx IDs which still reference the now-missing reasoning.
	console.log("\n=== Step 2: Simulate pi behavior — remove reasoning, keep fc_xxx IDs ===\n");

	const brokenReplayInput: OpenAI.Responses.ResponseInput = [
		{ role: "developer", content: "You are a coding assistant." },
		{ role: "user", content: [{ type: "input_text", text: "hi" }] },
		// Reasoning items removed (simulating transformMessages dropping empty thinking blocks)
		// Function calls kept WITH their fc_xxx IDs (the bug — IDs reference missing reasoning)
		...funcCalls,
		...toolResults,
	];

	console.log(`Replaying WITHOUT reasoning but WITH fc_xxx IDs (${funcCalls.length} function_calls)...`);
	try {
		await streamAndCollectItems(brokenReplayInput);
		console.log("  Replay succeeded (unexpected)");
	} catch (err: any) {
		console.log(`  Replay FAILED: ${err.message}`);
		if (err.message.includes("400")) {
			console.log("\n  CONFIRMED: Removing reasoning while keeping fc_xxx IDs causes 400.");
			console.log("  This is what happens in pi when reasoning has empty summary:");
			console.log("  transformMessages drops the empty thinking block, but fc_xxx IDs remain.");
		}
	}

	// Step 3: The fix — remove reasoning AND strip fc_xxx IDs
	console.log("\n=== Step 3: Apply fix — remove reasoning AND strip fc_xxx IDs ===\n");

	const fixedFuncCalls = funcCalls.map((fc) => ({ ...fc, id: undefined }));
	const fixedReplayInput: OpenAI.Responses.ResponseInput = [
		{ role: "developer", content: "You are a coding assistant." },
		{ role: "user", content: [{ type: "input_text", text: "hi" }] },
		...fixedFuncCalls,
		...toolResults,
	];

	console.log(`Replaying WITHOUT reasoning and WITHOUT fc_xxx IDs...`);
	try {
		const result = await streamAndCollectItems(fixedReplayInput);
		console.log(`  Replay OK: received ${result.length} items. Fix works.`);
	} catch (err: any) {
		console.log(`  Replay FAILED: ${err.message}`);
	}
}

main().catch(console.error);
