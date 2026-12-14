from dataclasses import dataclass, field


@dataclass
class Node:
    ref: str
    kind: str
    name: str
    properties: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Edge:
    source: str
    type: str
    target: str


RULES = [
    ("owner", "OWNED_BY", "group", False),
    ("system", "PART_OF", "system", False),
    ("domain", "PART_OF", "domain", False),
    ("subdomainOf", "PART_OF", "domain", False),
    ("subcomponentOf", "PART_OF", "component", False),
    ("dependsOn", "DEPENDS_ON", "component", False),
    ("providesApis", "PROVIDES_API", "api", False),
    ("consumesApis", "CONSUMES_API", "api", False),
    ("memberOf", "MEMBER_OF", "group", False),
    ("parent", "CHILD_OF", "group", False),
    ("apiConsumedBy", "CONSUMES_API", "component", True),
]


def to_ref(value: str, default_kind: str, namespace: str = "default") -> str:
    kind, rest = value.split(":", 1) if ":" in value else (default_kind, value)
    ns, name = rest.split("/", 1) if "/" in rest else (namespace, rest)
    return f"{kind.lower()}:{ns}/{name}"


def entity_ref(entity: dict) -> str:
    metadata = entity["metadata"]
    return to_ref(metadata["name"], entity["kind"], metadata.get("namespace", "default"))


def build_graph(entities: list[dict]) -> tuple[list[Node], list[Edge]]:
    nodes = []
    edges = set()
    for entity in entities:
        ref = entity_ref(entity)
        metadata = entity["metadata"]
        spec = entity.get("spec") or {}
        nodes.append(
            Node(
                ref=ref,
                kind=entity["kind"],
                name=metadata["name"],
                properties={
                    "title": metadata.get("title"),
                    "description": metadata.get("description"),
                    "type": spec.get("type"),
                    "lifecycle": spec.get("lifecycle"),
                },
            )
        )
        for field_name, relation, default_kind, reverse in RULES:
            values = spec.get(field_name) or []
            if isinstance(values, str):
                values = [values]
            for value in values:
                target = to_ref(value, default_kind, metadata.get("namespace", "default"))
                edges.add(Edge(target, relation, ref) if reverse else Edge(ref, relation, target))
    return nodes, sorted(edges, key=lambda e: (e.type, e.source, e.target))



id	category	question	source_topic	expected_retrieval_path	answer_basis	sample_answer	reviewed
1	Architecture & Ontology	What is the Entity System and what problem does it solve?	Overview	vector	inferred	The Entity System is the platform's central service for ingesting, resolving, and serving a unified view of entities across source systems, so downstream consumers and the knowledge agent query one consistent model instead of each reading raw source data directly.	TODO
2	Architecture & Ontology	What's the overall architecture of the Entity System, and what are its performance and reliability guarantees?	Architecture	both	confirmed	Performance: sub-millisecond graph queries via embedded LadybugDB, batch CDC processing for high-throughput sync, and connection pooling for PostgreSQL. Reliability: PostgreSQL as the durable source of truth, Kafka-style consumer offset tracking for at-least-once delivery, and an initial sync mechanism for disaster recovery.	TODO
3	Architecture & Ontology	What does the Ontology define in the Entity System?	Ontology	both	inferred	The ontology defines the canonical entity types, fields, and relationships the system recognizes, acting as the schema that incoming data is mapped and validated against.	TODO
4	Architecture & Ontology	What is Field Classification used for?	Ontology > Field Classification	keyword	inferred	Field Classification tags incoming data fields with their semantic type (identifier, attribute, relationship, etc.) so the ontology layer knows how to map and validate them.	TODO
5	Architecture & Ontology	How does the Validation step work in the ontology layer?	Ontology > Validation	both	inferred	Validation checks incoming records against the ontology's rules (required fields, types, allowed values) before they are accepted into the entity store, rejecting or flagging records that do not conform.	TODO
6	Ingestion	What does the gdm-ingestor service do?	Services > gdm-ingestor	keyword	inferred	gdm-ingestor pulls GDM data from its source system and converts it into the platform's standard message format before handing it off downstream.	TODO
7	Ingestion	How is gdm-data-ingestor different from gdm-ingestor?	Services > gdm-data-ingestor	keyword	inferred	gdm-data-ingestor likely handles a different source or a bulk/batch data path, while gdm-ingestor handles another feed or streaming path. Confirm the actual source systems each one covers.	TODO
8	Ingestion	What are Version 1 Protobuf Ingestors?	Version 1 Protobuf Ingestors	keyword	inferred	These are the original generation of ingestors that accept data serialized as Protobuf messages, as opposed to newer ingestion paths that may use a different format or version. Related to the rfcs/ingestion-v1 RFC.	TODO
9	Ingestion	How does CDC work with Debezium on Kubernetes here?	Debezium on Kubernetes	keyword	inferred	Debezium runs as a Kubernetes deployment that captures row-level changes from a source database's transaction log and publishes them as events to the streaming layer (Redpanda, Kafka-API compatible) for downstream ingestion.	TODO
10	Ingestion	What's in the gdm-ingestor Dev Runbook?	gdm-ingestor > Dev Runbook	keyword	inferred	The dev runbook covers how to run gdm-ingestor locally, required environment variables and credentials, and how to trigger a test ingestion run.	TODO
11	Match & Core	What is the match service responsible for?	match > Architecture	both	inferred	The match service resolves records referring to the same real-world entity across sources, linking or merging them into a single canonical entity record, backed by embedded LadybugDB for graph queries.	TODO
12	Match & Core	What is LadybugDB and how does match integrate with it?	match > LadybugDB Integration	keyword	confirmed	LadybugDB is an embedded graph database used directly inside the match service, giving it sub-millisecond graph queries. It is separate from the Apache AGE graph the knowledge agent itself builds from the nodes/edges catalog tables, that's a different graph for a different purpose.	TODO
13	Match & Core	What does the match Query API expose?	match > Query API	keyword	inferred	The Query API likely lets consumers look up a resolved entity by ID or search criteria and retrieve its merged attributes and linked records.	TODO
14	Match & Core	What happens during match's Startup Logic?	match > Startup Logic	keyword	inferred	Startup logic probably covers initial state loading, such as rebuilding in-memory caches or reconciling with LadybugDB before the service starts accepting traffic.	TODO
15	Match & Core	How does match handle Consumer Group Management?	match > Consumer Group Management	keyword	inferred	This covers how match's consumer group or groups on the streaming layer are configured, scaled, and rebalanced across instances.	TODO
16	Match & Core	Where is Consumer Lag tracked for match?	match > Consumer Lag	keyword	inferred	Consumer lag is tracked through consumer group offset metrics, exposed to whatever monitoring dashboard the team uses. Confirm which one.	TODO
17	Match & Core	What does the core service's API Reference cover?	core > API Reference	keyword	inferred	Likely the primary public API for reading and writing entities, separate from the internal match-specific Query API.	TODO
18	rag-sync	What does rag-sync do?	rag-sync > Overview	keyword	inferred	rag-sync takes resolved entities from the Entity System and publishes them into the retrieval store the knowledge agent queries, keeping the agent's knowledge current as entities change.	TODO
19	rag-sync	How does rag-sync keep retrieval data in sync with entity changes?	rag-sync (inferred)	both	inferred	It likely subscribes to entity change events over the streaming layer and incrementally updates or re-embeds the affected records in the retrieval index, rather than doing a full resync every time.	TODO
20	rag-sync	What alert runbooks exist specifically for rag-sync?	rag-sync Alert Runbooks	keyword	inferred	These likely cover sync lag exceeding a threshold, failed writes to the retrieval store, or the sync process falling behind its source topic.	TODO
21	Schema	How does Schema Versioning work in the Entity System?	Schema Versioning	keyword	inferred	New ontology or message schema versions are introduced in a backward compatible way, with consumers able to opt into a new version without breaking on the old one.	TODO
22	Schema	What happens if a schema change breaks an existing consumer?	Schema Versioning (inferred)	vector	inferred	The OpenAPI Quality Gate and schema versioning process should catch breaking changes before release. Confirm what the actual enforcement mechanism is.	TODO
23	Consuming	How do external consumers connect to the Entity System?	Building on Entity-System > How consumers connect	both	inferred	Consumers typically connect via the core API or by subscribing to the relevant streaming topics. Confirm which path is recommended for new integrations.	TODO
24	Consuming	What steps should a new consumer follow to test their integration?	Testing your integration	vector	inferred	New consumers likely use a sandbox or staging environment with sample entity data to validate their integration before going live.	TODO
25	Consuming	Where do I start if I want to build a new service on top of Entity System?	Building on Entity-System > Overview	vector	inferred	Start with the Overview and Architecture pages to understand the entity model, then the API Reference and consumer connection guide.	TODO
26	Development	What's the standard Developer Workflow for contributing?	Developer Workflow	keyword	inferred	Likely the usual branch, code review, CI, and deploy pipeline. Confirm any Entity System specific steps, such as ontology or schema review.	TODO
27	Development	What does the Code Generation step produce?	Code Generation	keyword	inferred	Probably generates client or server code and data models from the ontology or API schema, so services stay in sync with the canonical definitions.	TODO
28	Development	How is Distributed Tracing implemented here?	Distributed Tracing	keyword	inferred	Likely uses a standard tracing framework such as OpenTelemetry to trace a request across ingestion, match, and rag-sync. Confirm the actual tool used.	TODO
29	Development	Where do Entity System logs go and how do I query them?	Logging	both	inferred	Logs are likely centralized in whatever logging platform the DCS Platform uses. Confirm the specific tool and how to filter by service.	TODO
30	AI / Agent Workflows	What does AI Observability track?	AI Observability	keyword	inferred	Likely tracks agent performance metrics such as answer quality, retrieval accuracy, latency, and possibly hallucination or failure rates.	TODO
31	AI / Agent Workflows	What is the Triage Workflow?	Agent Workflows > Triage Workflow	keyword	inferred	A workflow where incoming issues are automatically reviewed, categorized, and routed, likely feeding into the Issue Tracker.	TODO
32	AI / Agent Workflows	How does the Issue Tracker connect to the Triage Workflow?	Issue Tracker	keyword	inferred	The triage workflow likely creates or updates tickets in the Issue Tracker automatically based on its classification.	TODO
33	AI / Agent Workflows	What determines Issue Priority during triage?	Issue Priority	keyword	inferred	Likely a combination of severity signals, affected system, and business rules. Confirm the actual scoring logic.	TODO
34	AI / Agent Workflows	What is Domain Context and how does it inform triage?	Domain Context	keyword	inferred	Domain context is likely background knowledge about the affected system or entity type that helps the triage workflow classify issues more accurately.	TODO
35	AI / Agent Workflows	What are Triage Labels used for?	Triage Labels	keyword	inferred	Labels likely categorize issues by type or affected component so they can be routed, filtered, and reported on consistently.	TODO
36	AI / Agent Workflows	What does the OpenAPI Quality Gate check before a change ships?	OpenAPI Quality Gate	keyword	inferred	Likely validates that API changes do not break the OpenAPI spec contract, such as removing fields or changing types consumers depend on.	TODO
37	RFCs	What problem does the Registration-Telemetry Ordering RFC solve?	RFCs > Registration-Telemetry Ordering	keyword	inferred	Likely addresses a race condition where telemetry events arrive before the related entity's registration is processed, causing them to be dropped or misattributed.	TODO
38	RFCs	What is Bounded Replay and why was it introduced?	RFCs > Bounded Replay	keyword	inferred	Likely a way to replay a limited window of messages, rather than the full topic, to recover from an incident without reprocessing everything.	TODO
39	RFCs	What does Audit Caller Identity enforce?	RFCs > Audit Caller Identity	keyword	inferred	Likely ensures every write or sensitive read is tagged with the identity of the calling service or user, for audit and accountability purposes.	TODO
40	Operations	When is a kafka-replay necessary and how do I run one?	Operations > kafka-replay	keyword	inferred	Used to reprocess messages after a bug fix or an outage caused missed or incorrectly processed events. Note the broker is actually Redpanda (Kafka-API compatible), which is why the tooling is still named kafka-replay. Confirm the exact command in the runbook.	TODO
41	Operations	What's the first step in the CNPG Alert Runbook?	Runbooks > CNPG Alert Runbooks	keyword	inferred	Likely checking the CloudNativePG cluster status and recent events before taking any remediation action.	TODO
42	Operations	What triggers a rag-sync lag alert?	rag-sync Alert Runbooks	both	inferred	Likely fires when the sync process falls behind its source topic by more than a defined time or message-count threshold.	TODO
43	Operations	What should I check first when an Ingestion Alert fires?	Ingestion Alert Runbooks	both	inferred	Likely check the ingestor's consumer lag and recent error logs first, to see if it is a transient issue or a stuck consumer.	TODO
44	Operations	How do I run Match Projection Recovery if match data looks wrong?	Match Projection Recovery	both	inferred	Likely a procedure to rebuild match's view of entities from the upstream source of truth. Confirm whether it is a full or partial rebuild.	TODO
45	Operations	What does the V1 Ingestion Canary check before a full rollout?	V1 Ingestion Canary	keyword	inferred	Likely runs a small sample of data through the new ingestion path and verifies correctness before the full rollout proceeds.	TODO
46	Operations	A pod keeps restarting, what does that runbook tell me to check?	Pod Restart Alert Runbooks	vector	inferred	Likely checking resource limits, recent deploys, and crash logs to identify whether it is an OOM kill, a bad config, or a code issue. There is a per-component page under pod-health-alerts (core, match, gdm-ingestor, gdm-data-ingestor).	TODO
47	Operations	How urgent is a Panic Alert compared to other alerts?	Panic Alert Runbook	both	inferred	Likely the highest severity alert, indicating a service crash or unrecoverable error needing immediate attention.	TODO
48	Operations	CDC Troubleshooting vs Debezium on Kubernetes docs, when do I use each?	CDC Troubleshooting	keyword	inferred	CDC Troubleshooting likely covers general data-correctness issues, while the Debezium page covers deployment or operational issues with the connector itself.	TODO
49	Operations	What do Kafka Consumer Offset Metrics tell me about consumer health?	Kafka Consumer Offset Metrics	both	inferred	They show how far behind a consumer is from the latest message on its topic (Redpanda, via the Kafka-compatible API). A growing lag usually signals a performance or failure problem.	TODO
50	Testing	What's the difference between Integration/E2E Setup and Unit Testing here?	Testing	keyword	inferred	Unit tests check individual components in isolation, while integration and E2E setup verifies the full pipeline, from ingestion through rag-sync, works together correctly.	TODO
51	Testing	What infrastructure does the Entity-System benchmark suite actually run against, and what does it measure?	Testing > Benchmarks (docs/testing/benchmarks.md)	vector	confirmed	The benchmark suite measures throughput and latency across the full data pipeline: site ingestion, GDM lifecycle and telemetry processing, CDC propagation, and init sync. It runs against real infrastructure, PostgreSQL, Redpanda, GreptimeDB, and LadybugDB, using testcontainers and Docker test images, not mocks.	TODO
52	Operations	I got paged for EntitySystemGdmTelemetryWriteLatency, what does that runbook say to do?	runbooks/ingestion-alerts/entity-system-gdm-telemetry-write-latency.md	keyword	confirmed	"This is a real, named alert runbook under ingestion-alerts for GDM telemetry write latency, likely tied to GreptimeDB write performance. Pull the full runbook text in, the search only surfaced the opening line (\Use this page when you are paged...\"")."""	TODO
