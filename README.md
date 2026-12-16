# RFC: Development of an AI Agent for Technical Knowledge Support in a Cloud Platform Environment

> **Revision note (v2):** Updated after review from Fatih Küpelikılınç on PR #812. Key changes: storage moves from Neo4j to LightRAG on Postgres, aligned with the existing RAG as a Service XRD (#661); the custom LangGraph agent is dropped in favor of deploying as an `XAgent` (harness: `claude`); the catalog is queried live via the Backstage Catalog API instead of copied into a graph; project context is passed as a tool parameter instead of read from a local file; the platform LLM gateway is used for models; self-hosted Langfuse is dropped for now; tools are exposed as a plain MCP server over HTTP for this phase, with formal `XMCPServer` registration left as a later, platform-side step; the original GraphRAG (Postgres + pgvector + Apache AGE) design is kept only as a local comparison baseline, not part of the proposed architecture.

## 1. Summary

This RFC proposes a proof-of-concept AI agent that answers technical questions for platform engineers and users, using the knowledge stored in Backstage.

**Problem.** Much of the platform knowledge already exists in Backstage, but it is spread across catalog entries and TechDocs pages. Finding an answer often means searching several places or asking a colleague, which interrupts both people. Some questions are hard to answer with keyword search alone, because they depend on how components relate to each other: which team owns a service, what depends on it, or where its data goes next. Developers also lack quick answers in the context of the repository they are working in.

**Proposal.** The system answers questions over the Backstage catalog and TechDocs for one domain (IotCore), using LightRAG on Postgres, the same storage pattern as the platform's RAG as a Service (#661), rather than a bespoke graph database. The Backstage Catalog API is queried live for relationship facts (owners, dependencies, consumers); TechDocs are indexed into LightRAG for semantic and keyword retrieval, with a cross-encoder reranker over LightRAG's hybrid results, and LightRAG's own extraction adding relations TechDocs describe but the catalog doesn't capture. Retrieval is project-aware: when a developer works in a repository, its catalog entity is passed as context. The agent runs as a platform `XAgent` (harness: `claude`), exposing its tools over a plain MCP server (HTTP) for this phase, so they can be used by this project's agent and by developers' coding assistants; formal `XMCPServer` registration is a later, platform-side step. The prototype runs locally, with a path to production that is a configuration change rather than a rewrite.

**Goals.** By the end of the internship, deliver a working prototype that:

- answers technical questions within one Backstage domain, citing its sources;
- retrieves from both the Backstage catalog (live, via the Catalog API) and TechDocs (indexed in LightRAG);
- uses the current repository's catalog entity as context, passed as a tool parameter;
- exposes its tools through an MCP server over HTTP, consumable by an `XAgent` and by developers' coding assistants (formal `XMCPServer` registration is a later, platform-side step, not part of this internship);
- ships a skill in the `dcs-iotcore` plugin (`platform.shared.agent-skills`) that teaches an agent when and how to use these tools;
- measures answer quality on a predefined set of test questions, against baselines including plain Backstage search, plain vector RAG, and LightRAG end to end.

**Non-goals.** The first version does not write to any production system, cover all of Backstage, integrate other sources such as Microsoft Loop, run as a production service, or replace human review of critical operational decisions.

## 2. Scope and users

The first version covers one or two systems within the **IotCore** domain, not the whole domain, with their components, APIs and resources, relationships and owners, and the TechDocs of those entities. Other systems, domains and sources are added only after the first version is evaluated.

**Users** are platform engineers and developers (directly or through their coding assistants), new joiners learning the platform, and product and support teams looking for owners and technical answers.

**Example questions**

| Type | Example | Answered mainly from |
|---|---|---|
| Relationship | Which team owns [component], and which components depend on it? | Catalog API (live query) |
| Data flow | Where does a device reading go after it is received? | LightRAG index, enriched from TechDocs |
| Documentation | How do I [common task] for [component]? | LightRAG index (TechDocs) |
| Project-aware | Which services will be affected if I change this API? | Current repository's entity (tool parameter) + catalog |

## 3. Proposed solution

### 3.1 Knowledge sources

| Source | Content | Use in the system |
|---|---|---|
| Backstage catalog | Domains, systems, components, APIs, resources, groups and their relationships | Queried live through the Catalog API for relationship questions; not copied into a separate graph |
| TechDocs | Component and architecture documentation (Markdown) | Indexed into LightRAG (semantic + keyword retrieval), linked to the owning entity |
| API definitions | OpenAPI / AsyncAPI specifications in the catalog | Indexed into LightRAG, linked to the API entity |
| Current project identity | Which project/repository a question is being asked in context of | Passed as a tool parameter at call time, not read from a local file by the tool itself. See 3.2 for how each runtime resolves it. |

The Q&A page is used as a basis for test questions. Microsoft Loop pages may be added in a later phase, if approved.

### 3.2 Architecture

**Entity and relationship model.** Node types mirror the Backstage catalog model: Domain, System, Component (service, library, website), API (openapi, asyncapi), Resource (database, topic, bucket), Group, Document, Chunk. There are no User nodes; Group is sufficient for ownership (see 3.3). Catalog relationship types (PART_OF, OWNED_BY, DEPENDS_ON, PROVIDES_API, CONSUMES_API, MEMBER_OF) are not stored in a separate graph; they are resolved by querying the Catalog API live. Each chunk ingested into LightRAG is tagged with the catalog reference of its owning entity (for example `component:default/<name>`), so retrieval can be boosted toward the current entity and its neighbours. LightRAG's own extraction targets a constrained vocabulary of additional relationship types the catalog does not capture (PUBLISHES_TO, SUBSCRIBES_TO, STORES_IN, READS_FROM), stored via `PGGraphStorage`, with the undirected-edge caveat noted below. An entity named only in TechDocs and not registered in the catalog is flagged for review rather than added silently.

```mermaid
flowchart TB
    subgraph SRC["Sources"]
        CAT["Backstage catalog (Catalog API, read-only token)"]
        DOCS["TechDocs (Markdown pages)"]
    end

    subgraph ING["Ingestion (offline)"]
        CHUNK["LightRAG ingestion: chunking, embedding, entity/relation extraction"]
    end

    subgraph PG["Postgres (RAG as a Service pattern, #661)"]
        KV[("PGKVStorage")]
        VEC[("PGVectorStorage")]
        GRAPH[("PGGraphStorage, LightRAG-extracted relations")]
        DOCSTATUS[("PGDocStatusStorage")]
    end

    subgraph CTX["Project context source"]
        LOCALFILE["Local catalog-info.yaml (local/dev runtime)"]
        NAMESPACE["XAgent namespace agents-&lt;project&gt; (deployed runtime)"]
    end

    subgraph MCP["MCP server (HTTP); XMCPServer registration is a later step"]
        GQ["get_entity, query_relationships: Catalog API calls, not graph copies"]
        SD["search_docs: LightRAG hybrid retrieval + reranker"]
        PC["get_project_context: project id received as a parameter"]
    end

    AGENT["XAgent (harness: claude): calls tools, writes answer with citations"]
    ASSIST["Developers' coding assistants"]
    ANS["Answer with citations, or 'I don't know'"]

    CAT --> GQ
    DOCS --> CHUNK
    CHUNK --> KV
    CHUNK --> VEC
    CHUNK --> GRAPH
    CHUNK --> DOCSTATUS
    VEC --> SD
    GRAPH -.-> SD

    LOCALFILE -.->|resolves project id, local only| PC
    NAMESPACE -.->|resolves project id, once deployed| PC

    MCP <-->|MCP| AGENT
    MCP <-->|MCP| ASSIST
    AGENT --> ANS
    ASSIST --> ANS
```

The system has two pipelines. **Ingestion** runs offline, when documentation changes, and builds the LightRAG index. **Querying** runs online for every question: relationship questions go to the live Catalog API; documentation and data-flow questions go to the LightRAG index.

**Ingestion**

1. **Documentation ingestion.** TechDocs are chunked and ingested directly into LightRAG, which handles embedding and storage against Postgres (`PGKVStorage`, `PGVectorStorage`, `PGDocStatusStorage`) in line with the RAG as a Service pattern.
2. **Relation extraction.** LightRAG's own extraction adds relations that TechDocs describe but the catalog doesn't capture (for example, which topic a service publishes to), stored via `PGGraphStorage`. **Caveat:** LightRAG's relations are undirected and keyed by node pair, so a pair like `PUBLISHES_TO`/`SUBSCRIBES_TO` on the same topic collapses into a single undirected edge (seen previously in the lightrag-sync project). Directional relationships are not relied on from LightRAG enrichment alone; where direction matters, the catalog (queried live) takes precedence.

**Querying**

3. **Tools (MCP server).** For this phase, exposed as a plain MCP server over HTTP; wrapping it as a formal `XMCPServer` resource is a later, platform-side step, outside this internship's scope.
   - `get_project_context`: resolves the catalog entity for a project identifier it receives as a parameter, rather than reading it itself. Who supplies that parameter differs by runtime: locally and in development, the calling harness reads it from `catalog-info.yaml` in the working repository; once deployed as an `XAgent`, the project is already known structurally from the agent's own namespace (`agents-<project>`), so no file read is needed at all. This keeps the tool itself identical in both cases; only the caller differs.
   - `get_entity` / `query_relationships`: answer relationship questions via live Backstage Catalog API calls (owners, dependencies, consumers), not a copied or duplicated graph.
   - `search_docs`: queries the LightRAG index using its hybrid retrieval modes (vector + keyword + graph), with a cross-encoder reranker selecting the best passages from the hybrid results, boosted toward the current entity and its catalog neighbours where project context is available.
4. **Agent.** Deployed as an `XAgent` with `harness: claude`, not a custom LangGraph agent. The agent calls the MCP server's tools, routes the question implicitly through tool selection, and writes an answer with citations. When retrieval finds nothing relevant, it says it does not know. Developers' coding assistants call the same tools directly through the same MCP endpoint.
5. **Observability.** Relies on the platform's existing tracing for `XAgent`/MCP gateway calls; self-hosting Langfuse is dropped for this phase. Ingestion steps are logged with structlog, with a run ID and the duration of each step.

The prototype runs locally against a LightRAG instance configured the same way as the RAG as a Service XRD (Postgres-backed), so moving it onto that service later is a configuration change, not a migration.

### 3.3 Permissions

The MCP gateway calls tools without forwarding the caller's identity, so the server cannot tell which human is asking, only which agent or project. For this phase, the system indexes and serves only content that is visible to everyone who can already see it in Backstage; there is no per-user filtering, and this is revisited once the gateway forwards caller tokens. `Group` ownership is used for attribution; no `User`-level nodes are modeled.

### 3.4 Technology (proposed, pending review)

| Part | Proposed choice |
|---|---|
| Language and tooling | Python 3.12, uv, pytest, ruff, mypy |
| Backstage access | Catalog API with a read-only token, queried live; TechDocs from source repositories or the TechDocs search index |
| Retrieval and enrichment | LightRAG, Postgres-backed (`PGKVStorage`, `PGVectorStorage`, `PGGraphStorage`, `PGDocStatusStorage`), same configuration pattern as RAG as a Service (#661); local cross-encoder reranker over LightRAG's hybrid results |
| Storage | Shared Postgres instance (per #661); no Neo4j |
| Agent runtime | `XAgent`, `harness: claude` |
| Tools | Plain MCP server over HTTP for this phase; `XMCPServer` registration (project-scoped) is a later, platform-side step |
| Skills | Packaged as a skill within the existing `dcs-iotcore` plugin in `platform.shared.agent-skills` |
| LLM and embeddings | Platform LLM gateway (model served there; no external or local model) |
| Observability | Platform's existing `XAgent`/MCP tracing; structlog for ingestion. Self-hosted Langfuse dropped for now |
| Local runtime | Docker Compose, matching the #661 LightRAG-on-Postgres configuration |


## 4. Alternatives considered

| Option | Decision and reason |
|---|---|
| Plain Backstage search | Used as the primary evaluation baseline. |
| Plain vector RAG | Weak on ownership/dependency questions. Used as a baseline. |
| LightRAG end to end, no live catalog | Less control over citations and project context. Used as a baseline. |
| GraphRAG (Postgres + pgvector + Apache AGE) | Kept and run locally only, as a comparison baseline, not part of the proposed architecture. |

## 5. Data, security and access

- **Read-only:** the system never writes to Backstage or any production system.
- **Least privilege:** the system uses a read-only Catalog API token with minimum scope, kept in a local `.env` file and never committed to Git.
- **No secrets or personal data** are indexed; content is filtered before it reaches the LLM.
- **Local data:** the LightRAG index and traces stay on the company laptop during the prototype.
- **Traceable answers:** every answer cites its sources.
- **Visibility and permissions:** see 3.3.

## 6. Evaluation plan

The test set has 30 to 40 questions with reference answers and sources, drawn from the Q&A page and real team questions, validated by an IotCore owner. It covers relationship, data-flow, documentation, project-aware and unanswerable questions, and part of it is held out for the final evaluation.

| Aspect | Metric |
|---|---|
| Retrieval | Recall@k and MRR |
| Index quality | Precision of LightRAG-extracted relationships (checked against the catalog and a manual sample) and of entity linking |
| Answer quality | Correctness and completeness, judged by humans and an LLM judge checked against them |
| Faithfulness | Every claim supported by the cited sources |
| Abstention | Says it doesn't know when the answer is missing |
| Efficiency | Latency and token cost per question |

**Comparisons**

1. **Baselines vs proposed system:** plain Backstage search, plain vector RAG, LightRAG end to end (no live catalog), and the proposed system, on the same questions.
2. **Ablations** of the proposed system: without the live catalog lookup, without the reranker, without LightRAG graph enrichment, and without project context, to show what each part contributes.
3. **Oracle run** with the correct sources given, to separate retrieval errors from generation errors.

The score threshold for saying "I don't know" is calibrated on a development split, not the test set, then evaluated on the held-out test set including unanswerable questions. With a few dozen questions, results show trends rather than strong statistical conclusions.

## 7. Timeline (approximately 150 hours)

The internship runs from 25 November 2026 to 29 January 2027, at about 20 hours per week. Holiday closures shift the dates but not the order.

| Week | Hours | Activity | Output |
|---|---|---|---|
| 1 | ~20 | GraphRAG (Postgres + pgvector + Apache AGE) built locally as the comparison baseline; agreement on scope and pilot systems | Working local GraphRAG baseline; approved RFC |
| 2–3 | ~40 | Live Catalog API integration; LightRAG ingestion of TechDocs on Postgres; draft test questions | Working LightRAG index for the pilot systems; draft test set |
| 4–5 | ~40 | `search_docs` with reranker and catalog tools; project context resolution; `XAgent` deployment and citations | Working agent answering with sources |
| 6 | ~20 | Plain MCP server (HTTP) exposing the tools; write and publish the IotCore skill to `platform.shared.agent-skills` | Tools usable from the `XAgent` and a coding assistant, with a skill describing how to use them |
| 7 | ~20 | Evaluation against the baselines, and ablations | Evaluation results |
| 8 | ~10 | Documentation, demo, handover | Final documentation and presentation |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Noisy LightRAG extraction, especially for relations | The catalog (live query) takes precedence over LightRAG-extracted relations where they disagree; directional relations are not taken from LightRAG enrichment alone (see 3.2); a sample of extracted relations is checked manually. |
| Outdated or contradictory documentation | Every answer cites its sources, so users can judge them. Conflicts between the catalog and TechDocs are flagged. |
| No caller identity at the MCP gateway | Index and serve only content visible to everyone for this phase (see 3.3); revisit once the gateway forwards caller tokens. |

## 9. Decision log

| Date | Decision | Decided by |
|---|---|---|
| 16 December 2026 | Pilot scope: IotCore domain, 1–2 systems to start | Chiara Caravello |
| 16 December 2026 | LightRAG on Postgres, not Neo4j, aligned with RAG as a Service (#661) | Fatih Küpelikılınç |
| 16 December 2026 | Drop the custom agent; deploy as `XAgent` | Fatih Küpelikılınç |
| 16 December 2026 | Query the Backstage catalog live via API, not copied into a graph | Fatih Küpelikılınç |
| 16 December 2026 | Tools exposed as a plain MCP server for now; `XMCPServer` registration deferred to a later, platform-side step | Fatih Küpelikılınç |
| 16 December 2026 | Keep the original GraphRAG design as a local-only comparison baseline | Chiara Caravello |
