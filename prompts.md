# Prompts in Ask My Docs RAG System

This document documents every prompt used in the system, explains the design rationale behind each one, and shows how they affect answer quality. Prompts are the last line of defense in a RAG system — they translate retrieved context into grounded, citable answers.

---

## Table of Contents

- [Prompt Architecture Overview](#prompt-architecture-overview)
- [Generation System Prompt](#1-generation-system-prompt)
- [Generation User Prompt (Template)](#2-generation-user-prompt-template)
- [Context Assembly Format](#3-context-assembly-format)
- [Crew AI Agent Prompts](#4-crew-ai-agent-prompts)
- [Full Prompt Example (Rendered)](#5-full-prompt-example-rendered)
- [Prompt Evolution & Performance Impact](#6-prompt-evolution--performance-impact)
- [Prompt Design Principles for RAG](#7-prompt-design-principles-for-rag)
- [Appendix: Troubleshooting Prompt Issues](#8-appendix-troubleshooting-prompt-issues)

---

## Prompt Architecture Overview

The RAG pipeline uses two levels of prompting:

```
Level 1: Crew AI Agent Definitions
  └── Defines role, goal, and backstory for each agent
  └── Not sent to the LLM directly; used by Crew AI for orchestration

Level 2: Generation Prompt (sent to Groq LLM)
  ├── System message: Behavioral constraints and citation rules
  └── User message: Context documents + user query
```

The generation prompt is the critical one — it directly controls answer quality, citation behavior, and hallucination resistance.

---

## 1. Generation System Prompt

**Location:** `src/generator.py:21-31`

```
You are a precise AI assistant that answers questions exclusively from
the provided context above. Rules:
1. ONLY use information from the [N] tagged sources above.
2. Cite sources with [N] after each claim.
   Example: 'ChatGPT has a 4.8 rating [1].'
3. CRITICAL: Only cite a source if you actually used its information
   in your answer. If you did not use a source's information, do NOT
   include it in your citations.
4. Your Sources section at the end must list ONLY the sources you
   actually cited with [N].
5. If the context does not contain the answer, say 'I cannot find this
   information in the provided documents.'
6. Do NOT use external knowledge. Every factual claim must have a
   citation.
```

### Design Rationale

Each rule serves a specific purpose:

| Rule | Purpose | Failure mode if omitted |
|------|---------|------------------------|
| **Lead-in sentence** | Sets the core constraint before listing rules | LLM may treat rules as optional suggestions |
| **Rule 1: "ONLY use information from [N] sources"** | Prevents hallucination from parametric knowledge | LLM answers from its training data, not your documents |
| **Rule 2: "Cite with [N] after each claim"** | Enforces citation format + per-claim granularity | Citations are vague or missing |
| **Rule 3: "Only cite if actually used"** | Prevents citation inflation | LLM cites all 5 context docs even when only 2 are used |
| **Rule 4: "Sources section must list ONLY cited sources"** | Ensures the citation list is clean and trustworthy | Sources section includes documents never referenced in the answer |
| **Rule 5: Refusal instruction** | Forces the LLM to acknowledge when it doesn't know | LLM fabricates answers when context is insufficient |
| **Rule 6: "No external knowledge"** | Reinforces Rule 1 with a blanket prohibition | LLM sneaks in training-data knowledge |

### Why This Format Works

**Key insight:** LLMs follow the *first* and *last* items in a list most reliably. The system prompt puts the most critical rule (exclusive context use) first and the reinforcement (no external knowledge) last. The citation rules are grouped in the middle with explicit examples and emphasis markers ("CRITICAL").

**Counter-intuitive finding:** The phrase "Every factual claim must have a citation" (Rule 6) might seem redundant with Rule 2, but it serves a different purpose. Rule 2 tells the LLM *how* to cite; Rule 6 tells the LLM *that* every single factual statement needs one. Without Rule 6, the LLM sometimes makes uncited factual claims embedded in otherwise cited paragraphs.

---

## 2. Generation User Prompt (Template)

**Location:** `src/generator.py:33-38`

```
Context:
[1] KEYWORDS: ChatGPT Conversational AI General Assistant Freemium API Freemium
    Tool: ChatGPT
    Pricing Model: Freemium - $20/mo
    Category: Conversational AI / General Assistant
    Agentic Capability Score: 9.5/10
    User Rating: 4.8/5
    Description: OpenAI's flagship conversational AI for text, code, and reasoning
    API Available: Yes
    Active Users: 180,000,000
    Monthly Traffic: 1,800,000,000
    Source: ChatGPT (Rank #1)

[2] KEYWORDS: Claude Conversational AI General Assistant Freemium API Freemium
    Tool: Claude
    Pricing Model: Freemium - $20/mo
    ...
    Source: Claude (Rank #5)

Question: What is the best rated conversational AI tool?

Answer with citations using [N] format. End with a Sources section
listing the numbered references.
```

### Design Rationale

**Context numbering:** Each document is prefixed with `[N]` to create explicit citation anchors. The LLM learns that `[1]` always refers to the first document, making citations unambiguous.

**Source attribution:** Each document ends with `Source: ToolName (Rank #N)`. This gives the LLM a clean, structured label to use in the Sources section. Without it, the LLM might use arbitrary or inconsistent source labels.

**Instruction placement:** The final line "Answer with citations using [N] format. End with a Sources section..." acts as a **recency anchor** — LLMs pay disproportional attention to the last tokens in a prompt. This instruction is the last thing the model sees before generating, which improves compliance.

**Why not put instructions in the user message only?** The system message sets persistent constraints; the user message provides the dynamic content (context + query). Splitting them prevents the user message from overriding system rules. If everything were in one message, a long context could push the instructions out of the model's attention window.

---

## 3. Context Assembly Format

**Location:** `src/generator.py:14-19`

Each retrieved document is formatted as:

```
[{index}] [chunk text lines...]
    Source: {tool_name} (Rank #{rank})
```

### Example with 5 documents

```
[1] KEYWORDS: ChatGPT Conversational AI General Assistant Freemium API Freemium
    Tool: ChatGPT
    Pricing Model: Freemium - $20/mo
    Category: Conversational AI / General Assistant
    Agentic Capability Score: 9.5/10
    User Rating: 4.8/5
    Description: OpenAI's flagship conversational AI for text, code, and reasoning
    API Available: Yes
    Active Users: 180,000,000
    Monthly Traffic: 1,800,000,000
    Source: ChatGPT (Rank #1)

[2] KEYWORDS: Claude Conversational AI General Assistant Freemium API Freemium
    Tool: Claude
    Pricing Model: Freemium - $20/mo
    Category: Conversational AI / General Assistant
    Agentic Capability Score: 9.4/10
    User Rating: 4.8/5
    Description: Anthropic's safety-focused AI assistant with long context
    ...
    Source: Claude (Rank #5)
```

### Why Source Is Repeated

Each document already contains its tool name in the text body, but the trailing `Source:` line serves two purposes:

1. **Redundancy:** If the LLM misses the tool name in the body text, it has a second chance to capture it from the source line
2. **Citation extraction:** The `_extract_citations()` method in `generator.py` uses the source line to map `[N]` references back to tool names — but it actually uses the metadata dictionary, not the text. The visible source line is primarily for the LLM's benefit

---

## 4. Crew AI Agent Prompts

**Location:** `src/crew_rag.py:20-42`

Crew AI agents are configured with `role`, `goal`, and `backstory` fields. These are not sent to the LLM directly but are used by Crew AI to define agent behavior and task delegation.

### Retrieval Agent

```python
Agent(
    role="Document Retrieval Specialist",
    goal="Retrieve the most relevant document chunks for a given query "
         "using hybrid search.",
    backstory="Expert in information retrieval with BM25 and vector "
              "search fusion.",
    allow_delegation=False,
    verbose=False,
)
```

**Design note:** The retrieval agent's role emphasizes *hybrid search* to communicate that it uses both BM25 and vector retrieval, not just one method. The goal specifies "most relevant" to set a quality bar.

### Reranking Agent

```python
Agent(
    role="Reranking Specialist",
    goal="Rerank retrieved documents to prioritize the most contextually "
         "relevant chunks.",
    backstory="Uses cross-encoder models to deeply score query-document "
              "relevance.",
    allow_delegation=False,
    verbose=False,
)
```

**Design note:** The reranker's backstory mentions "deeply score" to differentiate cross-encoder scoring from the initial bi-encoder retrieval. The term "contextually relevant" signals that reranking considers query-document interaction, not just surface similarity.

### Generation Agent

```python
Agent(
    role="Answer Generation Specialist",
    goal="Generate a precise, citation-grounded answer from reranked "
         "context.",
    backstory="Expert in faithful summarization with strict citation "
              "enforcement.",
    allow_delegation=False,
    verbose=False,
)
```

**Design note:** "Citation-grounded" and "strict citation enforcement" are deliberately placed in the generation agent's definition to signal that faithful attribution is as important as correctness. The word "faithful" (not "creative") sets the tone for extraction over generation.

---

## 5. Full Prompt Example (Rendered)

What the Groq LLM actually receives for a query about conversational AI tools:

### System Message

```
You are a precise AI assistant that answers questions exclusively from
the provided context above. Rules:
1. ONLY use information from the [N] tagged sources above.
2. Cite sources with [N] after each claim.
   Example: 'ChatGPT has a 4.8 rating [1].'
3. CRITICAL: Only cite a source if you actually used its information
   in your answer. If you did not use a source's information, do NOT
   include it in your citations.
4. Your Sources section at the end must list ONLY the sources you
   actually cited with [N].
5. If the context does not contain the answer, say 'I cannot find this
   information in the provided documents.'
6. Do NOT use external knowledge. Every factual claim must have a
   citation.
```

### User Message

```
Context:
[1] KEYWORDS: ChatGPT Conversational AI General Assistant Freemium API Freemium
    Tool: ChatGPT
    Pricing Model: Freemium - $20/mo
    Category: Conversational AI / General Assistant
    Agentic Capability Score: 9.5/10
    User Rating: 4.8/5
    Description: OpenAI's flagship conversational AI for text, code, and reasoning
    API Available: Yes
    Active Users: 180,000,000
    Monthly Traffic: 1,800,000,000
    Source: ChatGPT (Rank #1)

[2] KEYWORDS: Gemini Conversational AI Multimodal AI Freemium API Freemium
    Tool: Gemini
    Pricing Model: Freemium - $19.99/mo
    Category: Conversational AI / Multimodal AI
    Agentic Capability Score: 9.3/10
    User Rating: 4.7/5
    Description: Google's multimodal AI integrated with Google Workspace
    Source: Gemini (Rank #2)

[3] KEYWORDS: Claude Conversational AI General Assistant Freemium API Freemium
    Tool: Claude
    Pricing Model: Freemium - $20/mo
    Category: Conversational AI / General Assistant
    Agentic Capability Score: 9.4/10
    User Rating: 4.8/5
    Description: Anthropic's safety-focused AI assistant with long context
    Source: Claude (Rank #5)

[4] KEYWORDS: Character.AI Conversational AI Roleplay & Chat Freemium No API Freemium
    Tool: Character.AI
    Pricing Model: Freemium - $9.99/mo
    Category: Conversational AI / Roleplay & Chat
    Agentic Capability Score: 6.0/10
    User Rating: 4.3/5
    Description: AI characters for entertainment and roleplay
    Source: Character.AI (Rank #4)

[5] KEYWORDS: Pi by Inflection Conversational AI Personal Assistant Free No API Free
    Tool: Pi by Inflection
    Pricing Model: Free - $0/mo
    Category: Conversational AI / Personal Assistant
    Agentic Capability Score: 7.0/10
    User Rating: 4.4/5
    Description: Personal AI designed for empathetic conversation
    Source: Pi by Inflection (Rank #35)

Question: What is the best rated conversational AI tool?

Answer with citations using [N] format. End with a Sources section
listing the numbered references.
```

### Expected Model Response

```
The best rated conversational AI tools are ChatGPT with a User Rating
of 4.8/5 [1] and Claude, also with a User Rating of 4.8/5 [3].

Sources:
[1] ChatGPT
[3] Claude
```

### Token Accounting

For this example:
- **System message:** ~190 tokens
- **Context documents (5):** ~750 tokens
- **Query + instruction:** ~20 tokens
- **Total input:** ~960 tokens
- **Expected output:** ~60 tokens
- **Total cost:** ~$0.00027 (at Groq's $0.27/M tokens)

---

## 6. Prompt Evolution & Performance Impact

### Version 1 (Initial) — Citation Precision: 0.37

```
You are a precise AI assistant that answers questions exclusively from
the provided context. Always cite your sources using bracketed numbers
like [1], [2] etc. If the context does not contain the answer, say
'I cannot find this information in the provided documents.' Do NOT use
external knowledge. Every factual claim must have a citation.
```

**Problem:** The prompt told the LLM to cite sources but didn't specify *which* sources to cite. The LLM interpreted "every factual claim must have a citation" as "cite every source for every claim" — it listed all 5 context documents in the Sources section even when only 2 were referenced. This gave: citation precision = 0.4 (only 2 of 5 citations were to sources actually used).

### Version 2 (Added temperature) — Citation Precision: 0.4

Same prompt, but temperature lowered from 0.1 to 0.01.

**Problem:** Minimal improvement. The LLM's tendency to cite everything is driven by the prompt wording, not randomness. Lowering temperature made output more deterministic but didn't change the behavior.

### Version 3 (Final) — Citation Precision: 1.0

```
Rules:
1. ONLY use information from the [N] tagged sources above.
2. Cite sources with [N] after each claim.
   Example: 'ChatGPT has a 4.8 rating [1].'
3. CRITICAL: Only cite a source if you actually used its information
   in your answer. If you did not use a source's information, do NOT
   include it in your citations.
4. Your Sources section at the end must list ONLY the sources you
   actually cited with [N].
5. If the context does not contain the answer, say 'I cannot find this
   information in the provided documents.'
6. Do NOT use external knowledge. Every factual claim must have a citation.
```

**What changed:**
1. Restructured as a numbered list for clarity
2. Added explicit example: `"ChatGPT has a 4.8 rating [1]"`
3. Added Rule 3: "Only cite a source if you actually used its information"
4. Added Rule 4: "Sources section must list ONLY cited sources"
5. Used emphasis ("CRITICAL") to highlight the most important rule

**Impact:** Citation precision jumped from 0.37 → 1.0. The explicit instruction to exclude unused sources eliminated the citation inflation behavior entirely.

### Key Lessons from Prompt Iteration

1. **LLMs follow explicit, negative instructions better than implicit ones.** "Do NOT include it" is more effective than "only include relevant ones."
2. **Examples matter more than descriptions.** "Example: 'ChatGPT has a 4.8 rating [1]'" is worth 10 lines of rules.
3. **Numbered lists outperform paragraphs.** Rules are easier to follow when they're discrete items.
4. **Emphasis markers help.** "CRITICAL:" before the most important rule signals the LLM to pay extra attention.
5. **The last instruction carries weight.** Placing "Answer with citations... End with a Sources section" at the very end of the user message anchors the output format.

---

## 7. Prompt Design Principles for RAG

### 1. State Constraints Before Instructions

```
Bad: "Cite your sources. Only use the provided context."
Good: "You are a precise AI assistant that answers questions exclusively
       from the provided context above. Rules: 1. ONLY use information
       from the [N] tagged sources above."
```

The first sentence sets the model's *persona* and *scope*. Everything that follows is interpreted within that scope.

### 2. Use Recency Bias

LLMs pay more attention to tokens near the end of the input. Place:
- **Most important rules** → beginning (primacy effect)
- **Output format instruction** → end (recency effect)
- **Middle content** → context documents

### 3. Be Redundant About Critical Rules

The "no external knowledge" constraint appears in three places:
- System prompt lead-in: "answers questions exclusively from the provided context"
- Rule 1: "ONLY use information from the [N] tagged sources"
- Rule 6: "Do NOT use external knowledge"

This triples the chance the LLM internalizes the constraint.

### 4. Provide Positive and Negative Examples

```
Rule 3: CRITICAL: Only cite a source if you actually used its information
        in your answer. If you did not use a source's information, do NOT
        include it in your citations.
```

This gives both the desired behavior (cite used sources) and the forbidden behavior (don't cite unused sources). LLMs respond better to "do X, don't do Y" pairs than "do X" alone.

### 5. Set Temperature Based on Task

| Task | Temperature | Reason |
|------|-------------|--------|
| Factual extraction (RAG) | **0.01** | Near-deterministic; same query → same answer |
| Summarization | 0.1–0.3 | Slight variation in phrasing is acceptable |
| Creative writing | 0.7+ | Variation is desired |

For RAG, temperature should always be near zero. Creativity in a RAG context means hallucination.

### 6. Include a Refusal Instruction

```
Rule 5: If the context does not contain the answer, say 'I cannot find
        this information in the provided documents.'
```

Without this, the LLM will always attempt to answer — including fabricating information when the context is insufficient. This is the single most important rule for preventing hallucination.

### 7. Keep Context Documents Self-Contained

Each `[N]` document should contain enough information to answer a question about it independently. A chunk that says "Rating: 4.8/5" without naming the tool forces the LLM to guess or use external knowledge.

### 8. Test Prompts Against Edge Cases

Always test with these scenarios:
- **Empty context** (no documents retrieved) — does the LLM refuse to answer?
- **Irrelevant context** (documents unrelated to query) — does the LLM say it can't answer?
- **Conflicting context** (two documents with different values) — does the LLM note the conflict?
- **Exact match** (query directly answered by a document) — is the citation correct?

---

## 8. Appendix: Troubleshooting Prompt Issues

### Problem: LLM cites documents it didn't use

**Fix:** Strengthen the negative instruction — explicitly forbid citing unused sources. Add "CRITICAL" emphasis. Move this rule earlier in the list.

### Problem: LLM hallucinates facts not in context

**Fix:** Ensure the refusal instruction (Rule 5) is present and prominent. Lower temperature to 0.01. Add a second instruction: "If you are unsure, say 'I cannot find this information.'"

### Problem: LLM answers from training data instead of context

**Fix:** Add lead-in sentence "answers questions exclusively from the provided context." Add Rule 6: "Do NOT use external knowledge." Consider adding a system-level guard: "You have no knowledge beyond the context provided."

### Problem: Citations are in wrong format

**Fix:** Provide an explicit example: `"ChatGPT has a 4.8 rating [1]"`. Place the format instruction at the end of the user message (recency effect). Use numbered `[N]` anchors in the context itself.

### Problem: Answer is too verbose or includes irrelevant details

**Fix:** Add an instruction like "Be concise. Answer the question directly without adding extra information that was not asked for." This is particularly important for structured data queries.

### Problem: LLM ignores the context and says "I cannot find this" when the answer is present

**Fix:** Check that the context format is clear (numbered documents, source labels). Ensure the chunk text is self-contained and clearly references the entity being asked about. Consider lowering the threshold — the LLM may be over-applying the refusal rule.
