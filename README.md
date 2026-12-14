# personal-assistant-agent
Code base to create personal assistant agents. It includes code that create a simple one first. It then keep adding more functionality incrementally.   

## Document-grounded terminal chatbot

Install the project dependencies and set `OPENAI_API_KEY` in your environment. Put
PDF, TXT, or Markdown reference files in a `knowledge_base/` folder beside
`chatbot_rag.py`, then run:

```bash
python3 chatbot_rag.py
```

The first run indexes local documents with OpenAI embeddings and saves the index
as `knowledge_base/.document_index.npz`. Later runs reuse it while document names,
contents, and indexing settings are unchanged; adding, removing, or editing a
document triggers a rebuild. Delete that cache file to force a rebuild manually.
Each question still needs a query embedding for retrieval. The chatbot can also
use OpenAI web search for current or external information. Embedding and
web-search requests may incur API charges.

## Chatbot with hallucination checking

`chatbot_rag_eval.py` extends the document-grounded chatbot with a second agent
that reviews every answer before it is shown. It uses the same `knowledge_base/`
folder and index cache as `chatbot_rag.py`. Run it with:

```bash
python3 chatbot_rag_eval.py
```

The LangGraph pipeline is `chatbot -> evaluator`:

1. **Chatbot** answers from the retrieved local excerpts and, when needed, web search.
2. **Evaluator** (temperature 0) splits the answer into factual claims and checks
   each against the local excerpts and the answer's web citations. It reports:
   - `verdict`: `grounded`, `partially_grounded`, `hallucinated`, or `no_claims`
   - `accuracy_score`: an estimate from 0 to 100 of how likely the answer is to
     be accurate, based on how well the sources back it
   - each claim's status (`supported`, `web_cited`, `unsupported`, `contradicted`)
     and a short reasoning

Example output after an answer:

```
[Evaluation] verdict: partially_grounded | accuracy score: 55/100
  Reasoning: ...
  ! unsupported: <claim>
```

Notes:

- The evaluator only sees the links of web sources, not their pages, so
  web-sourced claims are marked `web_cited` and score lower than claims backed by
  local documents.
- Evaluations are kept out of the conversation history, so they don't affect
  later answers.
- If the evaluation call fails, the chat continues and prints a notice.
- Set `EVALUATOR_MODEL` at the top of the file to use a different judge model.
  The evaluator adds one extra model call per question, which may incur API charges.
