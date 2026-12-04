# RFC: Development of an AI Agent for Technical Knowledge Support in a Cloud Platform Environment

## 1. Summary

This RFC proposes a proof-of-concept AI agent that answers technical questions for platform engineers and users, using the knowledge stored in Backstage.

**Problem.** Much of the platform knowledge already exists in Backstage, but it is spread across catalog entries and TechDocs pages. Finding an answer often means searching several places or asking a colleague, which interrupts both people. Some questions are hard to answer with keyword search alone, because they depend on how components relate to each other: which team owns a service, what depends on it, or where its data goes next. Developers also lack quick answers in the context of the repository they are working in.

**Proposal.** The core of the knowledge graph is built directly from the Backstage catalog: domains, systems, components, APIs, resources and their relationships. LightRAG then enriches the graph with information found only in TechDocs, following the same ontology. Questions are answered with hybrid retrieval (graph queries, semantic search and keyword search), and every answer cites its sources. Retrieval is project-aware: when a developer works in a repository, that repository's catalog entity is the starting point for retrieval. A lightweight MCP server exposes all capabilities as tools, so they can be used by this project's agent and by developers' coding assistants. The prototype runs locally.

**Goals.** By the end of the internship, deliver a working prototype that:

- answers technical questions within one Backstage domain, citing its sources;
- retrieves from both the Backstage catalog and TechDocs;
- uses the current repository's catalog entity as context;
- exposes its tools through an MCP server;
- measures answer quality on a predefined set of test questions.

**Non-goals.** The first version does not write to any production system, cover all of Backstage, integrate other sources such as Microsoft Loop, run as a production service, or replace human review of critical operational decisions.

## 2. Scope and users

The first version covers one Backstage domain, **IotCore**: its systems, components, APIs and resources with their relationships and owners, and the TechDocs of those entities. Other domains and sources are added only after the first version is evaluated.

**Users** are platform engineers and developers (directly or through their coding assistants), new joiners learning the platform, and product and support teams looking for owners and technical answers.

**Example questions**

| Type | Example | Answered mainly from |
|---|---|---|
| Relationship | Which team owns [component], and which components depend on it? | Catalog graph |
| Data flow | Where does a device reading go after it is received? | Graph enriched from TechDocs |
| Documentation | How do I [common task] for [component]? | TechDocs |
| Project-aware | Which services will be affected if I change this API? | Current repository's entity + graph |

## 3. Proposed solution

### 3.1 Knowledge sources

| Source | Content | Use in the system |
|---|---|---|
| Backstage catalog | Domains, systems, components, APIs, resources, groups and their relationships | Loaded directly into Neo4j as the core of the graph, through the Catalog API or, as a fallback, from catalog YAML files |
| TechDocs | Component and architecture documentation (Markdown) | Semantic and keyword search, and LightRAG extraction, linked to the owning entity |
| API definitions | OpenAPI / AsyncAPI specifications in the catalog | Semantic and keyword search, linked to the API entity |
| Local `catalog-info.yaml` | Catalog definition of the current repository | Identifies the current entity for project-aware retrieval |

The Q&A page is used as a basis for test questions. Microsoft Loop pages may be added in a later phase, if approved.

### 3.2 Architecture

```mermaid
flowchart TB
    subgraph SRC["Sources"]
        CAT["Backstage catalog<br/>(Catalog API, read-only token)"]
        DOCS["TechDocs<br/>(Markdown pages)"]
    end

    subgraph ING["Ingestion (offline)"]
        MAP["Ontology mapping<br/>typed nodes and relations,<br/>data-quality checks"]
        CHUNK["Chunking and embedding<br/>by section, linked to entity"]
        LR["LightRAG enrichment<br/>ontology-constrained extraction,<br/>entity resolution"]
    end

    subgraph NEO["Neo4j (one database)"]
        KG[("Knowledge graph<br/>source: catalog | techdocs")]
        VEC[("Vector index<br/>semantic search")]
        FTS[("Full-text index<br/>BM25 keyword search")]
    end

    subgraph MCP["MCP server (tools)"]
        GQ["query_graph, get_entity<br/>predefined Cypher templates"]
        SD["search_docs<br/>vector + BM25, RRF fusion,<br/>project boost, reranker"]
        PC["get_project_context<br/>current repo to catalog entity"]
    end

    LOCAL["Local repository<br/>catalog-info.yaml"]
    AGENT["Project agent (LangGraph)<br/>router, tools, answer"]
    ASSIST["Developers' coding assistants"]
    ANS["Answer with citations<br/>or 'I don't know'"]
    OBS["Observability<br/>Langfuse, structlog"]

    CAT --> MAP
    DOCS --> CHUNK
    DOCS --> LR
    MAP -->|exact relations| KG
    LR -->|extra relations| KG
    CHUNK --> VEC
    CHUNK --> FTS
    CHUNK -.->|HAS_DOC / HAS_CHUNK| KG

    KG --> GQ
    VEC --> SD
    FTS --> SD
    KG -.-> SD
    LOCAL --> PC

    MCP <-->|MCP| AGENT
    MCP <-->|MCP| ASSIST
    AGENT --> ANS
    ASSIST --> ANS
    OBS -.- AGENT
```

The system has two pipelines. **Ingestion** runs offline, when the data changes, and builds the knowledge base. **Querying** runs online for every question and uses what was stored.

**Ingestion**

1. **Catalog ingestion.** Catalog entities are mapped to typed nodes and relationships following the ontology (section 3.3) and loaded into Neo4j without LLM extraction. This is the exact backbone of the graph. Data-quality checks report relationships that point to missing entities and documents that match no entity.
2. **Documentation ingestion.** TechDocs are split into chunks by section and linked to their entity. Each chunk is stored with an embedding in a **vector index** for semantic search, and in a **full-text index** (BM25) for exact names such as services, topics and error codes.
3. **Enrichment with LightRAG.** LightRAG reads the chunks and extracts entities and relationships that the catalog lacks, such as which topic a service publishes to. Extraction is constrained to the ontology's entity types; extracted names are matched to existing catalog nodes, and free-text relations are normalised to the ontology's relationship types. Every relationship records its source (`catalog` or `techdocs`), and the catalog takes precedence when they disagree.

**Querying**

4. **Tools (MCP server).**
   - `get_project_context`: identifies the catalog entity of the developer's current repository.
   - `get_entity` and `query_graph`: answer relationship questions through **predefined Cypher templates** (owners, dependencies, consumers, paths between entities), rather than queries written by the LLM.
   - `search_docs`: **hybrid search**. Vector and BM25 results are merged with Reciprocal Rank Fusion; chunks of the current entity and its graph neighbours are ranked higher, without excluding other results; a cross-encoder **reranker** then selects the best passages.
5. **Agent.** A single LangGraph agent first **routes** the question (relationship, documentation, project-aware or out of scope), calls the matching tools, and writes an answer with citations. When retrieval finds nothing relevant, it says it does not know. Developers' coding assistants call the same tools directly through MCP.
6. **Observability.** LLM and tool calls are traced with Langfuse; ingestion steps are logged with structlog, with a run ID and the duration of each step.

The prototype runs locally, with Neo4j and Langfuse in Docker.

### 3.3 Graph schema (initial)

The ontology follows the Backstage catalog model.

- **Nodes:** Domain, System, Component (service, library, website), API (openapi, asyncapi), Resource (database, topic, bucket), Group, User, Document, Chunk.
- **Catalog relationships:** PART_OF, OWNED_BY, DEPENDS_ON, PROVIDES_API, CONSUMES_API, MEMBER_OF.
- **Documentation relationships:** HAS_DOC (Entity → Document), HAS_CHUNK (Document → Chunk), MENTIONS (Chunk → Entity).
- **Extracted from TechDocs by LightRAG:** PUBLISHES_TO, SUBSCRIBES_TO (Component → topic), STORES_IN, READS_FROM (Component → database).

Each catalog node keeps its Backstage reference (for example `component:default/<name>`) as a unique key. Entities found only in TechDocs, such as a service not registered in the catalog, are added with `source: techdocs` and flagged for review. The schema will be checked against the kinds and types actually used in the catalog.

### 3.4 Technology (proposed, pending review)

| Part | Proposed choice |
|---|---|
| Language and tooling | Python 3.12, uv, pytest, ruff, mypy |
| Backstage access | Catalog API with a read-only token; TechDocs from source repositories or the TechDocs search index |
| Graph enrichment | LightRAG, constrained to the ontology (LlamaIndex Property Graph Index as the alternative) |
| Storage | Neo4j: knowledge graph, vector index and full-text (BM25) index in one database |
| Retrieval | Hybrid search with Reciprocal Rank Fusion; local cross-encoder reranker; predefined Cypher templates |
| Agent and tools | LangGraph (single agent with a router); Python MCP SDK |
| LLM and embeddings | [to be confirmed]: internal, approved external, or local model |
| Observability | Langfuse (self-hosted) for LLM and tool calls; structlog for ingestion |
| Local runtime | Docker Compose |

## 4. Alternatives considered

| Option | Decision and reason |
|---|---|
| Plain vector RAG | Weak on ownership, dependency and data-flow questions. **Used as the evaluation baseline.** |
| LightRAG end to end, with its own query modes | Less control over the schema, citations and project context. **Used as a second baseline.** |
| Unconstrained LLM graph extraction | Inconsistent names and duplicates; ignores the structure already in the catalog. Not proposed. |
| LLM-generated Cypher queries | Error-prone and a security risk. Replaced by predefined query templates. |
| Multi-agent system | More LLM calls, harder to debug and evaluate. A router in a single agent covers the need for this proof of concept. |
| LlamaIndex Property Graph Index | Viable alternative for extraction; compared if time allows. |
| Fine-tuning a model | Costly, goes stale as documentation changes, and gives no citations. Not proposed. |

## 5. Data, security and access

- **Read-only:** the system never writes to Backstage or any production system.
- **Least privilege:** the system uses a read-only token with minimum scope, kept in a local `.env` file and never committed to Git.
- **No secrets or personal data** are indexed; content is filtered before it reaches the LLM.
- **Local data:** the graph, indexes and traces stay on the company laptop during the prototype.
- **Traceable answers:** every answer cites its sources.

## 6. Evaluation plan

The test set has [30–40] questions with reference answers and sources, drawn from the Q&A page and real team questions and validated by [name]. It covers relationship, data-flow, documentation, project-aware and unanswerable questions, and part of it is held out for the final evaluation.

| Aspect | Metric |
|---|---|
| Retrieval | Recall@k and MRR |
| Graph quality | Precision of LightRAG relationships (checked against the catalog and a manual sample) and of entity linking |
| Answer quality | Correctness and completeness, judged by humans and an LLM judge checked against them |
| Faithfulness | Every claim supported by the cited sources |
| Abstention | Says it doesn't know when the answer is missing |
| Efficiency | Latency and token cost per question (Langfuse) |

**Comparisons**

1. **Baselines vs proposed system:** plain vector RAG, LightRAG end to end, and the ontology-driven system, on the same questions.
2. **Ablations** of the proposed system: without BM25, without the reranker, without LightRAG enrichment, and without project context, to show what each part contributes.
3. **Oracle run** with the correct sources given, to separate retrieval errors from generation errors.
4. LightRAG vs LlamaIndex for extraction, if time allows.

The score threshold for saying "I don't know" is calibrated on the test set, including unanswerable questions. With a few dozen questions, results show trends rather than strong statistical conclusions.

## 7. Timeline (≈150 hours)

The internship runs from 25 November 2026 to 29 January 2027, at about 20 hours per week. Holiday closures shift the dates but not the order.

| Week | Hours | Activity | Output |
|---|---|---|---|
| 1 | ~20 | Study of existing approaches; agreement on scope, pilot domain and access; first pipeline on Backstage's public example catalog | Approved RFC; ingestion skeleton |
| 2–3 | ~40 | Catalog into Neo4j; chunking, vector and BM25 indexes; LightRAG enrichment with entity resolution; draft test questions | Knowledge base for the pilot domain; draft test set |
| 4–5 | ~40 | Hybrid search with reranker, graph templates, project context; LangGraph agent with router and citations | Working agent answering with sources |
| 6 | ~20 | MCP server exposing the tools | Tools usable from a coding assistant |
| 7 | ~20 | Evaluation against the baselines, and ablations | Evaluation results |
| 8 | ~10 | Documentation, demo, handover | Final documentation and presentation |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Delayed access to Backstage or TechDocs | I request a read-only token in week 1. Until access is granted, I develop the pipeline on Backstage's public example catalog, with no Danfoss data. |
| LLM or embeddings not approved for internal data | I confirm the approved models early. The models are configurable, so the system can switch to an internal or local model without code changes. |
| Noisy LightRAG extraction, especially with small models | LightRAG is constrained to the ontology, extracted names are resolved against the catalog, and each relation records its source. The catalog takes precedence, and I check a sample of extracted relations manually. |
| Outdated or contradictory documentation | Every answer cites its sources, so users can judge them. Conflicts between the catalog and TechDocs are flagged. |
| Scope grows beyond 150 hours | I keep the scope to one domain. If time runs short, the LlamaIndex comparison and extra interfaces are dropped first. |

## 9. Questions for reviewers

1. Should the first version cover the whole IotCore domain, or start with one or two of its systems?
2. Is the scope right for a 150-hour proof of concept, and is the graph approach worth it compared with plain vector RAG?
3. Which LLM and embedding model are approved for internal documents, including for LightRAG extraction?
4. How should the read-only Backstage token be issued, and is self-hosted Langfuse acceptable for prompts and responses?
5. Are LightRAG and Neo4j suitable for the existing environment, or are there preferred internal frameworks?
6. Who validates the test questions, and does the evaluation plan meet the team's expectations?
7. After the local prototype, where should the system run, who should use it, and should answers respect Backstage permissions?
8. Which AI coding assistants are approved, and may they connect to an MCP server?

## 10. Decision log

| Date | Decision | Reason | Decided by |
|---|---|---|---|
| [date] | Start with the IotCore domain | Suggested by the team as the pilot domain | Chiara Caravello |
| [date] | Build a local-first prototype; decide deployment later with the team | Faster to build and test during the internship | [name] |
| [date] | Use Backstage as the only source for the first version; Microsoft Loop later | Keep scope small and data structured | [name] |
