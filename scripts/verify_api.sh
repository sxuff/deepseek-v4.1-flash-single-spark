#!/usr/bin/env bash
# End-to-end curl verification for tabbyAPI serving DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw
# Tests:
#   1. /v1/models lists DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw
#   2. Non-streaming /v1/chat/completions separates <think> into reasoning_content and answer into content
#   3. /v1/chat/completions with tools parses <｜DSML｜> calls into structured OpenAI tool_calls
#   4. Streaming ("stream": true) multi-turn conversation + /proc/meminfo UMA stability check
#
# Usage:
#   ./scripts/verify_api.sh
#   API_BASE=http://127.0.0.1:5000/v1 EVIDENCE_DIR=./evidence/api ./scripts/verify_api.sh

set -euo pipefail

API_BASE="${API_BASE:-http://127.0.0.1:5000/v1}"
API_KEY="${API_KEY:-not-needed}"
MODEL_ID="${MODEL_ID:-DeepSeek-V4.1-Flash-1214-EXL3-1.60bpw}"
EVIDENCE_DIR="${EVIDENCE_DIR:-}"

have_jq() { command -v jq >/dev/null 2>&1; }
pp() { if have_jq; then jq .; else cat; echo; fi; }
save_ev() {
    local name="$1"
    if [[ -n "$EVIDENCE_DIR" ]]; then
        mkdir -p "$EVIDENCE_DIR"
        cat > "$EVIDENCE_DIR/$name"
        cat "$EVIDENCE_DIR/$name"
    else
        cat
    fi
}
mem_snapshot() {
    awk '/^(MemTotal|MemAvailable|MemFree|Cached|Buffers|SwapTotal|SwapFree):/ {printf "%s %s %s  ", $1, $2, $3} END {print ""}' /proc/meminfo
}

echo "=== 0. Pre-test Host /proc/meminfo ==="
MEM_PRE="$(mem_snapshot)"
echo "$MEM_PRE"

echo
echo "=== 1. Checking GET ${API_BASE}/models ==="
MODELS_JSON="$(curl -fsS "${API_BASE}/models" -H "Authorization: Bearer ${API_KEY}")"
printf '%s\n' "$MODELS_JSON" | save_ev "models.json" | pp

echo
echo "=== 2. Testing Chat Completion + Reasoning (<think> separation) ==="
REASONING_JSON="$(curl -fsS "${API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL_ID}\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"You are a concise systems engineer. Keep your thinking brief.\"},
      {\"role\": \"user\", \"content\": \"In two sentences, explain why unified memory page cache matters on an NVIDIA DGX Spark.\"}
    ],
    \"temperature\": 1.0,
    \"top_p\": 0.95,
    \"max_tokens\": 1024
  }")"
printf '%s\n' "$REASONING_JSON" | save_ev "reasoning.json" | pp

echo
echo "=== 3. Testing DeepSeek-V4.1 Tool Calling (tool_format: deepseek_v41 / <｜DSML｜>) ==="
TOOLS_JSON="$(curl -fsS "${API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL_ID}\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"You are a concise systems assistant. Call the provided tool immediately with brief reasoning.\"},
      {\"role\": \"user\", \"content\": \"Check the current unified memory status on node spark-01 using the provided tool.\"}
    ],
    \"tools\": [
      {
        \"type\": \"function\",
        \"function\": {
          \"name\": \"get_node_memory\",
          \"description\": \"Return available unified memory in GiB for a DGX Spark node.\",
          \"parameters\": {
            \"type\": \"object\",
            \"properties\": {
              \"hostname\": {\"type\": \"string\", \"description\": \"DGX Spark hostname\"}
            },
            \"required\": [\"hostname\"]
          }
        }
      }
    ],
    \"tool_choice\": \"auto\",
    \"temperature\": 1.0,
    \"top_p\": 0.95,
    \"max_tokens\": 1024
  }")"
printf '%s\n' "$TOOLS_JSON" | save_ev "tools.json" | pp

echo
echo "=== 4. Testing Streaming (stream=true) Multi-Turn + UMA Stability ==="
STREAM1="$(curl -fsS -N "${API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL_ID}\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"Be very brief.\"},
      {\"role\": \"user\", \"content\": \"Remember the code word SPARK41 and reply with OK.\"}
    ],
    \"temperature\": 1.0,
    \"top_p\": 0.95,
    \"max_tokens\": 512,
    \"stream\": true
  }")"
printf '%s\n' "$STREAM1" | save_ev "stream_turn1.sse" | tail -n 15
MEM_T1="$(mem_snapshot)"
echo "Mem after turn 1: $MEM_T1"

STREAM2="$(curl -fsS -N "${API_BASE}/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer ${API_KEY}" \
  -d "{
    \"model\": \"${MODEL_ID}\",
    \"messages\": [
      {\"role\": \"system\", \"content\": \"Be very brief.\"},
      {\"role\": \"user\", \"content\": \"Remember the code word SPARK41 and reply with OK.\"},
      {\"role\": \"assistant\", \"content\": \"OK\"},
      {\"role\": \"user\", \"content\": \"What was the code word? Reply with just the word.\"}
    ],
    \"temperature\": 1.0,
    \"top_p\": 0.95,
    \"max_tokens\": 512,
    \"stream\": true
  }")"
printf '%s\n' "$STREAM2" | save_ev "stream_turn2.sse" | tail -n 15
MEM_T2="$(mem_snapshot)"
echo "Mem after turn 2: $MEM_T2"

if [[ -n "$EVIDENCE_DIR" ]]; then
    {
        echo "pre:   $MEM_PRE"
        echo "turn1: $MEM_T1"
        echo "turn2: $MEM_T2"
    } > "$EVIDENCE_DIR/meminfo_stability.txt"
fi

echo
echo "=== Verification complete ==="
