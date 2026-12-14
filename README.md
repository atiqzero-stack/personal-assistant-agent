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
