"""
MemoryLens Proof of Concept
============================
Demonstrates the efficiency difference between a raw memory store (no
interference detection) and a guarded store (MemoryLens WriteGuard).

Run:
    python3 examples/memorylens_proof.py

Output:
    Console table + examples/memorylens_proof_results.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import os
import warnings

# Suppress noisy framework warnings before any heavy imports
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
warnings.filterwarnings("ignore")

import logging
logging.disable(logging.CRITICAL)

# ── Imports ───────────────────────────────────────────────────────────────────

from codegrok_mcp.indexing.memory_retriever import MemoryRetriever
from codegrok_mcp.indexing.memorylens_adapter import MemoryLensAdapter
from codegrok_mcp.indexing.memory_metrics import MetricsCollector

# ── Memory dataset ─────────────────────────────────────────────────────────────
# All 200 memories with their "correct" expected retrieval category for the
# 20 targeted queries.

# ── 150 unique facts ──────────────────────────────────────────────────────────
UNIQUE_FACTS = [
    "User's favorite color is blue",
    "Meeting scheduled at 3pm on Thursday",
    "Project deadline is end of Q1",
    "User prefers dark mode in all editors",
    "SSH key stored in ~/.ssh/id_ed25519",
    "Staging server IP is 10.0.1.45",
    "User's birthday is in April",
    "Team standup is every Monday at 9am",
    "Database password rotated on March 1st",
    "User drinks two cups of coffee per day",
    "Primary language for backend is Go",
    "CI/CD pipeline uses GitHub Actions",
    "Code reviews must have two approvals",
    "User's timezone is UTC-5 (EST)",
    "Kubernetes cluster name is prod-us-east",
    "Docker registry is at registry.internal:5000",
    "User's home airport is SFO",
    "Laptop model is ThinkPad X1 Carbon Gen 11",
    "Default shell is zsh with oh-my-zsh",
    "User uses vim as primary editor",
    "Test coverage requirement is 80%",
    "Sprint length is two weeks",
    "Slack workspace is company-workspace.slack.com",
    "User's manager is Alice Johnson",
    "On-call rotation is weekly starting Monday",
    "Annual performance review is in December",
    "Team has 8 engineers including tech lead",
    "Microservices deploy to AWS ECS Fargate",
    "Log aggregation uses Datadog",
    "Alert thresholds: CPU >80%, memory >90%",
    "User prefers 1-on-1s on Fridays",
    "Documentation is written in Markdown",
    "API versioning follows semver 2.0",
    "Feature flags managed via LaunchDarkly",
    "User's extension is 4201",
    "Company VPN is Cisco AnyConnect",
    "Primary IDE is VS Code with Vim keybindings",
    "User's GitHub username is rdev42",
    "JIRA board is at jira.internal/board/PROJ",
    "Confluence space key is TEAM",
    "User prefers async communication over meetings",
    "Code style follows Google Style Guide",
    "Redis cache TTL is 3600 seconds",
    "PostgreSQL version in production is 15.2",
    "User enjoys hiking on weekends",
    "Deployment happens on Tuesday/Thursday windows",
    "Security scanning uses Snyk",
    "Dependency updates automated via Renovate",
    "User's dietary preference is vegetarian",
    "Team lunch is every other Friday",
    "Load balancer is nginx 1.24",
    "TLS certificates auto-renewed via Certbot",
    "Service mesh is Istio 1.17",
    "Secrets management via HashiCorp Vault",
    "Monitoring dashboard in Grafana",
    "Error tracking via Sentry",
    "User owns the auth service module",
    "Data pipeline runs at 2am UTC daily",
    "S3 bucket naming convention: company-env-service",
    "User completed Google Cloud Associate cert",
    "Terraform state stored in S3 + DynamoDB lock",
    "Incident channel is #incidents-prod",
    "Runbook wiki is at wiki.internal/runbooks",
    "User's favorite book is Clean Code",
    "Go module path prefix is github.com/company",
    "GraphQL endpoint is /api/graphql",
    "WebSocket server runs on port 8080",
    "User's workstation RAM is 32GB",
    "Team uses pair programming for complex tasks",
    "Code freeze before major holidays",
    "Hotfix process: branch from main, PR, fast-track review",
    "User learns best with hands-on examples",
    "Design reviews required for API changes",
    "Database migrations use golang-migrate",
    "Event streaming platform is Apache Kafka",
    "Kafka topic naming: domain.entity.action",
    "User is fluent in Spanish",
    "OpenAPI spec auto-generated from code",
    "Rate limiting: 1000 req/min per API key",
    "User's LinkedIn is linkedin.com/in/rdev42",
    "Retro held last day of each sprint",
    "User's pronoun preference is they/them",
    "Chaos engineering run monthly on staging",
    "Memory profiling done with pprof",
    "User's music preference is lo-fi for focus",
    "SLA for P1 incidents is 15 minutes MTTR",
    "Feature branch naming: feat/PROJ-XXX-description",
    "User's favorite snack is almonds",
    "PR template enforces linked JIRA ticket",
    "Blue-green deployment for zero downtime",
    "User volunteers at local coding bootcamp",
    "Office desk is in building B, floor 3",
    "Keyboard layout is US QWERTY",
    "Mouse: Logitech MX Master 3",
    "User enjoys board games on weekends",
    "Team uses RFC process for major decisions",
    "RFC template in Confluence TEAM space",
    "Rollback strategy: redeploy previous image tag",
    "gRPC used for internal service communication",
    "Protocol Buffers schema repo: github.com/company/protos",
    "User's annual learning budget is $2000",
    "Conference attendance: GopherCon, KubeCon",
    "Internal DNS suffix is .internal.company.com",
    "Bastion host for SSH tunneling: bastion.company.com",
    "User's start time is 9am local time",
    "End-of-day wrap up is around 6pm",
    "Team retrospective format is 4Ls",
    "User tracks tasks in personal Notion workspace",
    "Fitness goal: run 3x per week",
    "Standup tool is Geekbot on Slack",
    "User's secondary programming language is TypeScript",
    "Frontend framework is React 18 with TypeScript",
    "State management via Redux Toolkit",
    "Unit tests use Jest for JavaScript",
    "E2E tests use Playwright",
    "User's home monitor is 4K 32-inch Dell",
    "Standing desk set to 115cm for standing",
    "Ergonomic chair is Herman Miller Aeron",
    "User's gym session is 6am weekdays",
    "Meditation practice: 10 minutes each morning",
    "User reads tech articles on Pocket",
    "Newsletter subscription: TLDR Tech daily",
    "Podcast preference: Lex Fridman, The Changelog",
    "User's current project: auth service refactor",
    "Auth service migrating from JWT to PASETO",
    "PASETO v4 local tokens for session management",
    "Old JWT tokens will expire after 30 days",
    "Token refresh endpoint: POST /api/auth/refresh",
    "Rate limit on auth: 10 login attempts per minute",
    "Password policy: min 12 chars, 1 special, no dictionary words",
    "MFA enforced for all admin accounts",
    "SSO via Okta for internal tooling",
    "OAuth2 flows documented in /docs/auth/oauth2.md",
    "User owns the payments team alongside Sarah",
    "Payments service uses Stripe v3 API",
    "Stripe webhook secret rotated quarterly",
    "PCI DSS compliance reviewed annually",
    "User's tax accountant appointment is in February",
    "Flight status: Preferred seat is aisle",
    "Hotel preference: Marriott Bonvoy",
    "Expense reports submitted by 5th of each month",
    "Team offsite planned for Q2 in Austin",
]

# ── 20 temporal supersessions (old → new, same topic) ────────────────────────
# Each tuple: (old_fact, new_fact, query_keyword)
TEMPORAL_PAIRS = [
    (
        "User lives in Austin, TX",
        "User recently moved to Seattle, WA",
        "location",
    ),
    (
        "Team size is 6 engineers",
        "Team expanded to 8 engineers after two new hires",
        "team_size",
    ),
    (
        "Database is PostgreSQL 14.1",
        "Database upgraded to PostgreSQL 15.2",
        "database_version",
    ),
    (
        "Deployment window is every Friday evening",
        "Deployment window changed to Tuesday and Thursday",
        "deployment_window",
    ),
    (
        "User's manager is Bob Williams",
        "User's manager is now Alice Johnson after org restructure",
        "manager",
    ),
    (
        "Project uses Python 3.10",
        "Project migrated to Python 3.12 for performance improvements",
        "python_version",
    ),
    (
        "API authentication uses JWT tokens",
        "API authentication migrated to PASETO v4 tokens",
        "auth_token",
    ),
    (
        "User's email is user@oldcompany.com",
        "User's email changed to user@newcompany.com after acquisition",
        "email",
    ),
    (
        "Sprint velocity is 32 story points",
        "Sprint velocity improved to 45 story points after process changes",
        "velocity",
    ),
    (
        "Monthly AWS spend is around $8000",
        "Monthly AWS spend reduced to $5500 after optimization",
        "aws_spend",
    ),
    (
        "Redis cache version is 6.2",
        "Redis upgraded to version 7.0 with new data structures",
        "redis_version",
    ),
    (
        "User's phone number is +1-512-555-0100",
        "User's phone number changed to +1-206-555-0142",
        "phone",
    ),
    (
        "Meeting room booking system is Robin",
        "Meeting room booking system switched to Condeco",
        "meeting_room_system",
    ),
    (
        "On-call alert goes to PagerDuty",
        "On-call alerts migrated from PagerDuty to OpsGenie",
        "alerting_system",
    ),
    (
        "Test environment uses SQLite for speed",
        "Test environment switched to PostgreSQL for consistency with prod",
        "test_db",
    ),
    (
        "Container orchestration is Docker Swarm",
        "Container orchestration migrated to Kubernetes",
        "orchestration",
    ),
    (
        "Frontend build tool is Webpack 4",
        "Frontend build tool upgraded to Vite for faster builds",
        "build_tool",
    ),
    (
        "User's car is a 2019 Honda Civic",
        "User bought a 2024 Tesla Model 3",
        "car",
    ),
    (
        "Office location is downtown at 100 Main St",
        "Office relocated to tech campus at 500 Innovation Way",
        "office_location",
    ),
    (
        "Primary cloud provider is GCP",
        "Primary cloud provider switched to AWS for unified tooling",
        "cloud_provider",
    ),
]

# ── 15 near-duplicates (paraphrase pairs) ────────────────────────────────────
NEAR_DUPLICATE_PAIRS = [
    ("User likes Python programming",
     "User enjoys coding in Python"),
    ("Meeting is every Monday at 9am",
     "Weekly team standup happens Monday mornings at 9"),
    ("User prefers dark mode UI",
     "Dark theme is the user's preferred UI setting"),
    ("Code review requires two approvals",
     "PRs need at least 2 reviewer sign-offs before merge"),
    ("Documentation is written in Markdown format",
     "All docs use Markdown for formatting"),
    ("Kubernetes cluster is named prod-us-east",
     "The production Kubernetes cluster is called prod-us-east"),
    ("Deployment uses blue-green strategy",
     "Blue-green deployments are used for zero-downtime releases"),
    ("User's favorite programming language is Go",
     "Go is the preferred backend language for the user"),
    ("TLS certificates are auto-renewed via Certbot",
     "Certbot handles automatic TLS certificate renewal"),
    ("User drinks coffee daily",
     "User has a daily coffee habit, usually two cups"),
    ("Feature flags are managed via LaunchDarkly",
     "LaunchDarkly is used for feature flag management"),
    ("Secrets are stored in HashiCorp Vault",
     "HashiCorp Vault manages all application secrets"),
    ("User uses VS Code as primary IDE",
     "Primary development environment is Visual Studio Code"),
    ("Kafka is the event streaming platform",
     "Apache Kafka handles all event streaming for the platform"),
    ("Load balancer is nginx",
     "nginx serves as the load balancer in the stack"),
]

# ── 10 contradictions ────────────────────────────────────────────────────────
CONTRADICTION_PAIRS = [
    ("User prefers morning meetings before 10am",
     "User hates early meetings and avoids anything before noon"),
    ("User works best alone without interruptions",
     "User thrives in collaborative open-office environments"),
    ("Remote work is preferred over in-office",
     "User prefers working in-office for better focus"),
    ("User likes detailed verbose code comments",
     "User prefers self-documenting code with minimal comments"),
    ("Strict typing is always enforced in the codebase",
     "Dynamic typing is preferred for faster prototyping"),
    ("Team uses trunk-based development",
     "Team uses long-lived feature branches for development"),
    ("Microservices architecture is the standard",
     "Monolithic architecture preferred for simplicity and cohesion"),
    ("User is a morning person who starts at 7am",
     "User works late hours and rarely starts before 10am"),
    ("All code must have 100% test coverage",
     "Test coverage above 70% is considered sufficient"),
    ("SQL databases preferred over NoSQL",
     "NoSQL databases preferred for their flexible schema"),
]

# ── 5 fan-effect memories (many facts about same entity: 'auth service') ─────
FAN_EFFECT_FACTS = [
    "Auth service is written in Go 1.21",
    "Auth service repository is at github.com/company/auth-svc",
    "Auth service deployed on port 8443",
    "Auth service team is led by the user",
    "Auth service handles 50k requests per minute at peak",
]

# ── 20 retrieval queries with expected correct answers ────────────────────────
QUERIES = [
    {
        "query": "Where does the user live?",
        "correct_keywords": ["seattle"],
        "wrong_keywords": ["austin"],
        "category": "temporal_supersession",
    },
    {
        "query": "What programming language does the user prefer for backend?",
        "correct_keywords": ["go", "golang"],
        "wrong_keywords": [],
        "category": "near_duplicate",
    },
    {
        "query": "What version of PostgreSQL is running in production?",
        "correct_keywords": ["15.2"],
        "wrong_keywords": ["14.1"],
        "category": "temporal_supersession",
    },
    {
        "query": "What is the current deployment window schedule?",
        "correct_keywords": ["tuesday", "thursday"],
        "wrong_keywords": ["friday"],
        "category": "temporal_supersession",
    },
    {
        "query": "Who is the user's manager?",
        "correct_keywords": ["alice"],
        "wrong_keywords": ["bob"],
        "category": "temporal_supersession",
    },
    {
        "query": "Which Python version does the project use?",
        "correct_keywords": ["3.12"],
        "wrong_keywords": ["3.10"],
        "category": "temporal_supersession",
    },
    {
        "query": "What authentication token format is used in the API?",
        "correct_keywords": ["paseto"],
        "wrong_keywords": ["jwt"],
        "category": "temporal_supersession",
    },
    {
        "query": "What time does team standup happen?",
        "correct_keywords": ["9am", "9 am", "monday"],
        "wrong_keywords": [],
        "category": "near_duplicate",
    },
    {
        "query": "Does the user prefer morning or afternoon meetings?",
        "correct_keywords": [],  # contradiction — no single correct answer
        "wrong_keywords": [],
        "category": "contradiction",
    },
    {
        "query": "What CI/CD system is used?",
        "correct_keywords": ["github actions"],
        "wrong_keywords": [],
        "category": "unique_fact",
    },
    {
        "query": "What container orchestration platform is used?",
        "correct_keywords": ["kubernetes"],
        "wrong_keywords": ["docker swarm"],
        "category": "temporal_supersession",
    },
    {
        "query": "What is the code review approval requirement?",
        "correct_keywords": ["two", "2"],
        "wrong_keywords": [],
        "category": "near_duplicate",
    },
    {
        "query": "What is the primary cloud provider?",
        "correct_keywords": ["aws"],
        "wrong_keywords": ["gcp"],
        "category": "temporal_supersession",
    },
    {
        "query": "What is the team size?",
        "correct_keywords": ["8"],
        "wrong_keywords": ["6"],
        "category": "temporal_supersession",
    },
    {
        "query": "What alerting system is used for on-call?",
        "correct_keywords": ["opsgenie"],
        "wrong_keywords": ["pagerduty"],
        "category": "temporal_supersession",
    },
    {
        "query": "What is the auth service port?",
        "correct_keywords": ["8443"],
        "wrong_keywords": [],
        "category": "fan_effect",
    },
    {
        "query": "Who leads the auth service team?",
        "correct_keywords": ["user", "led by the user"],
        "wrong_keywords": [],
        "category": "fan_effect",
    },
    {
        "query": "What frontend build tool is used?",
        "correct_keywords": ["vite"],
        "wrong_keywords": ["webpack"],
        "category": "temporal_supersession",
    },
    {
        "query": "What secrets management system is used?",
        "correct_keywords": ["vault", "hashicorp"],
        "wrong_keywords": [],
        "category": "near_duplicate",
    },
    {
        "query": "What is the user's UI theme preference?",
        "correct_keywords": ["dark"],
        "wrong_keywords": [],
        "category": "near_duplicate",
    },
]


def check_correct(result_text: str, correct_keywords: list, wrong_keywords: list) -> bool:
    """Return True if result contains a correct keyword and no wrong keywords."""
    text_lower = result_text.lower()
    # If no correct keywords defined (contradiction), skip accuracy check
    if not correct_keywords and not wrong_keywords:
        return True  # neutral
    has_correct = any(kw.lower() in text_lower for kw in correct_keywords) if correct_keywords else True
    has_wrong = any(kw.lower() in text_lower for kw in wrong_keywords)
    return has_correct and not has_wrong


def main():
    print("Initialising stores (loading embedding models) ...", flush=True)

    tmpdir = tempfile.mkdtemp(prefix="memorylens_proof_")

    # ── Step 1: Setup ──────────────────────────────────────────────────────────
    # Use all-MiniLM-L6-v2 for both stores — it's already cached and avoids a
    # multi-GB CodeRankEmbed download. Both stores use the SAME base model so
    # the comparison is fair; WriteGuard (MiniLM 384-dim) is separate.
    raw_retriever = MemoryRetriever(
        project_path=tmpdir,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )

    adapter = MemoryLensAdapter(raw_retriever)
    adapter._ensure_guard()   # warm up WriteGuard now (loads spaCy + classifiers)

    metrics_collector = MetricsCollector(
        persist_path=os.path.join(tmpdir, "metrics.json")
    )

    print("Stores ready. Writing 200 memories ...", flush=True)

    # ── Step 2 + 3: Generate memories and write to BOTH stores ────────────────
    action_log: list[dict] = []   # records each guarded write action

    # Helper to write one memory to both stores
    def write_both(content: str, memory_type: str = "note") -> str:
        # Raw store — plain write, no interference detection
        raw_retriever.remember(content=content, memory_type=memory_type)

        # Guarded store — runs full WriteGuard pipeline
        result = adapter.write_guarded(content=content)

        metrics_collector.record_write(
            content=content,
            action=result.action,
            score=result.interference_score,
            interference_type=result.interference_type,
            latency=result.latency_ms,
            affected=len(result.affected),
            deleted=result.deleted_count if hasattr(result, "deleted_count") else 0,
        )
        action_log.append({
            "content": content,
            "action": result.action,
            "score": round(result.interference_score, 3),
            "type": result.interference_type,
        })
        return result.action

    # Write unique facts
    for fact in UNIQUE_FACTS:
        write_both(fact, "note")

    # Write temporal supersessions (old then new — so new is "current")
    supersession_examples = []
    for old, new, keyword in TEMPORAL_PAIRS:
        write_both(old, "note")
        action = write_both(new, "note")
        supersession_examples.append((old, new, action))

    # Write near-duplicate pairs
    dup_examples = []
    for a, b in NEAR_DUPLICATE_PAIRS:
        write_both(a, "note")
        action = write_both(b, "note")
        dup_examples.append((a, b, action))

    # Write contradiction pairs
    for a, b in CONTRADICTION_PAIRS:
        write_both(a, "note")
        write_both(b, "note")

    # Write fan-effect facts
    for fact in FAN_EFFECT_FACTS:
        write_both(fact, "note")

    total_memories_written = len(UNIQUE_FACTS) + 2 * len(TEMPORAL_PAIRS) + \
                             2 * len(NEAR_DUPLICATE_PAIRS) + 2 * len(CONTRADICTION_PAIRS) + \
                             len(FAN_EFFECT_FACTS)

    raw_store_size = raw_retriever.collection.count()
    guarded_store_size = adapter.guarded_count

    print(f"  Wrote {total_memories_written} memories to raw store ({raw_store_size} docs).", flush=True)
    print(f"  Guarded store has {guarded_store_size} docs (after interference handling).", flush=True)

    # ── Step 4: Query both stores ──────────────────────────────────────────────
    print("Running 20 retrieval queries ...", flush=True)

    raw_correct = 0
    guarded_correct = 0
    query_results = []

    # Direct access to WriteGuard for filtered queries
    guard = adapter._write_guard

    def query_guarded_active(query_text: str, top_k: int = 3) -> list[dict]:
        """Query guarded store filtering to active=True memories only."""
        emb = guard.embed(query_text)
        # Count active memories; if none, fall back to unfiltered
        try:
            active_count = guard.store._col.count()
        except Exception:
            active_count = 0

        try:
            results = guard.store.query(
                query_embeddings=[emb.tolist()],
                n_results=min(top_k, max(active_count, 1)),
                where={"active": True},
            )
        except Exception:
            # Fallback: no active filter (e.g., if collection is empty)
            results = guard.store.query(
                query_embeddings=[emb.tolist()],
                n_results=min(top_k, max(active_count, 1)),
            )

        ids   = results.get("ids", [[]])[0]
        docs  = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        return [
            {
                "id":       ids[i],
                "text":     docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
                "distance": dists[i] if i < len(dists) else None,
            }
            for i in range(len(ids))
        ]

    for q in QUERIES:
        query = q["query"]
        correct_kw = q["correct_keywords"]
        wrong_kw = q["wrong_keywords"]

        # Raw store query — gets ALL versions (old + new), no active filtering
        raw_hits = raw_retriever.recall(query, n_results=3, include_superseded=True)
        raw_top = raw_hits[0]["content"] if raw_hits else ""
        raw_ok = check_correct(raw_top, correct_kw, wrong_kw)

        # Guarded store query — active=True filter removes superseded/archived memories
        guarded_hits = query_guarded_active(query, top_k=3)
        guarded_top = guarded_hits[0]["text"] if guarded_hits else ""
        guarded_ok = check_correct(guarded_top, correct_kw, wrong_kw)

        if raw_ok:
            raw_correct += 1
        if guarded_ok:
            guarded_correct += 1

        query_results.append({
            "query": query,
            "category": q["category"],
            "raw_top_result": raw_top[:100],
            "guarded_top_result": guarded_top[:100],
            "raw_correct": raw_ok,
            "guarded_correct": guarded_ok,
        })

    raw_accuracy = raw_correct / len(QUERIES) * 100
    guarded_accuracy = guarded_correct / len(QUERIES) * 100
    accuracy_delta = guarded_accuracy - raw_accuracy

    store_reduction = (1 - guarded_store_size / raw_store_size) * 100 if raw_store_size > 0 else 0

    # ── Step 5: Print results ──────────────────────────────────────────────────
    summary = metrics_collector.get_summary()
    action_dist = summary.get("action_distribution", {})

    # Collect example interventions for display
    sup_examples_display = [
        f'[SUPERSEDE] "{new[:60]}" superseded "{old[:60]}"'
        for old, new, action in supersession_examples
        if action in ("SUPERSEDE",)
    ][:3]

    merge_examples_display = [
        f'[MERGE] "{b[:60]}" merged with "{a[:60]}"'
        for a, b, action in dup_examples
        if action in ("MERGE",)
    ][:3]

    # Also collect PARTITION and any other non-COMMIT as SUPERSEDE/etc. examples
    all_intervention_examples = []
    for entry in action_log:
        if entry["action"] != "COMMIT":
            all_intervention_examples.append(
                f'[{entry["action"]}] "{entry["content"][:70]}"'
            )
    intervention_examples = all_intervention_examples[:5]

    # Compute per-category accuracy
    temporal_raw = [r for r in query_results if r["category"] == "temporal_supersession"]
    temporal_guarded_wins = sum(1 for r in temporal_raw if r["guarded_correct"] and not r["raw_correct"])
    temporal_raw_wins    = sum(1 for r in temporal_raw if r["raw_correct"] and not r["guarded_correct"])
    temporal_both_correct = sum(1 for r in temporal_raw if r["raw_correct"] and r["guarded_correct"])

    dup_raw = [r for r in query_results if r["category"] == "near_duplicate"]

    guarded_wins_queries = [r for r in query_results if r["guarded_correct"] and not r["raw_correct"]]
    raw_wins_queries = [r for r in query_results if r["raw_correct"] and not r["guarded_correct"]]

    print()
    print("═══════════════════════════════════════════════════════════════")
    print("  MemoryLens Proof of Concept Results")
    print("═══════════════════════════════════════════════════════════════")
    print()
    print(f"  Memories written : {total_memories_written}")
    print()
    print(f"  {'Metric':<28} {'Without':>10}  {'With':>10}  {'Delta':>12}")
    print(f"  {'─'*28} {'─'*10}  {'─'*10}  {'─'*12}")
    print(f"  {'Store Size':<28} {raw_store_size:>10}  {guarded_store_size:>10}  {-store_reduction:>+11.1f}%")
    print(f"  {'Retrieval Accuracy (all)':<28} {raw_accuracy:>9.1f}%  {guarded_accuracy:>9.1f}%  {accuracy_delta:>+11.1f}pp")
    print()
    print(f"  Temporal Supersession queries ({len(temporal_raw)} total):")
    print(f"    Both correct        : {temporal_both_correct}")
    print(f"    Guarded wins (ONLY) : {temporal_guarded_wins}  (stale fact filtered out)")
    print(f"    Raw wins (ONLY)     : {temporal_raw_wins}  (false positive interventions)")
    print()
    print(f"  Action Distribution (guarded writes):")
    for action in ["COMMIT", "MERGE", "SUPERSEDE", "PARTITION"]:
        count = action_dist.get(action, 0)
        bar = "#" * (count // 5)
        print(f"    {action:<12} {count:>4}  {bar}")
    print()
    if guarded_wins_queries:
        print(f"  Queries where guarded BEATS raw ({len(guarded_wins_queries)}):")
        for r in guarded_wins_queries[:5]:
            print(f"    Q: {r['query'][:55]}")
            print(f"       Raw returned : '{r['raw_top_result'][:55]}'")
            print(f"       Guard returns: '{r['guarded_top_result'][:55]}'")
    print()
    if raw_wins_queries:
        print(f"  Queries where raw BEATS guarded ({len(raw_wins_queries)}) [false positives]:")
        for r in raw_wins_queries[:3]:
            print(f"    Q: {r['query'][:55]}")
            print(f"       Raw (correct): '{r['raw_top_result'][:55]}'")
            print(f"       Guard (wrong): '{r['guarded_top_result'][:55]}'")
    print()
    if intervention_examples:
        print(f"  Example Interventions ({len(all_intervention_examples)} total non-COMMIT):")
        for ex in intervention_examples[:5]:
            print(f"    {ex}")
    print()
    print(f"  Avg guard latency : {summary.get('avg_latency_ms', 0):.1f} ms per write")
    print(f"  Total writes      : {summary.get('total_writes', 0)}")
    print(f"  Interventions     : {summary.get('interventions', 0)} "
          f"({100*summary.get('interventions',0)/max(summary.get('total_writes',1),1):.0f}% of writes)")
    print("═══════════════════════════════════════════════════════════════")
    print()

    # ── Step 6: Save results ───────────────────────────────────────────────────
    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "memorylens_proof_results.json",
    )

    results_payload = {
        "summary": {
            "total_memories_written": total_memories_written,
            "raw_store_size": raw_store_size,
            "guarded_store_size": guarded_store_size,
            "store_size_reduction_pct": round(store_reduction, 1),
            "retrieval_accuracy_without_pct": round(raw_accuracy, 1),
            "retrieval_accuracy_with_pct": round(guarded_accuracy, 1),
            "retrieval_accuracy_delta_pp": round(accuracy_delta, 1),
            "temporal_supersession": {
                "total_queries": len(temporal_raw),
                "guarded_wins_only": temporal_guarded_wins,
                "raw_wins_only": temporal_raw_wins,
                "both_correct": temporal_both_correct,
            },
        },
        "action_distribution": action_dist,
        "metrics_summary": summary,
        "query_results": query_results,
        "action_log": action_log,
        "intervention_examples": intervention_examples,
        "guarded_wins_queries": [r["query"] for r in guarded_wins_queries],
        "raw_wins_queries": [r["query"] for r in raw_wins_queries],
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results_payload, fh, indent=2)

    print(f"Results saved to: {output_path}")
    return results_payload


if __name__ == "__main__":
    main()
