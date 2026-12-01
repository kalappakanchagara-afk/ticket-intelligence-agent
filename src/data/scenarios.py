from dataclasses import dataclass
from typing import List, Optional


@dataclass(frozen=True)
class ServiceDef:
    affected_service: str
    owner_team: str
    tier: str
    depends_on: List[str]
    runbook_link: str


@dataclass(frozen=True)
class ScenarioDef:
    scenario_id: str
    name: str
    can_be_diagnosed: bool
    affected_services: List[str]
    root_cause_service: str
    category: str
    priority: str
    ticket_count: int
    change_type: Optional[str]          # Must match enum or None
    change_summary: Optional[str]
    symptom_hints: List[str]
    resolution_hints: List[str]
    root_cause_label: str
    forced_region: Optional[str] = None
    forced_reporter_team: Optional[str] = None
    time_pattern: str = "after_change"  # after_change | peak_hours | daily_cron | random


# 12-service catalog with exact columns & Tier enum ("Tier 1", "Tier 2", "Tier 3")
SERVICE_CATALOG: List[ServiceDef] = [
    ServiceDef("api-gateway", "platform-edge", "Tier 1", ["auth-service"], "https://wiki.internal.corp/runbooks/api-gateway"),
    ServiceDef("auth-service", "identity-team", "Tier 1", ["user-db", "redis-cache"], "https://wiki.internal.corp/runbooks/auth-service"),
    ServiceDef("payments-api", "payments-core", "Tier 1", ["orders-db", "redis-cache"], "https://wiki.internal.corp/runbooks/payments-api"),
    ServiceDef("checkout-web", "storefront-ui", "Tier 1", ["api-gateway", "payments-api", "cart-service"], "https://wiki.internal.corp/runbooks/checkout-web"),
    ServiceDef("cart-service", "commerce-core", "Tier 2", ["redis-cache", "inventory-api"], "https://wiki.internal.corp/runbooks/cart-service"),
    ServiceDef("inventory-api", "supply-chain", "Tier 2", ["orders-db"], "https://wiki.internal.corp/runbooks/inventory-api"),
    ServiceDef("notification-worker", "comms-team", "Tier 3", ["message-broker"], "https://wiki.internal.corp/runbooks/notification-worker"),
    ServiceDef("search-service", "discovery-team", "Tier 2", ["analytics-pipeline"], "https://wiki.internal.corp/runbooks/search-service"),
    ServiceDef("analytics-pipeline", "data-eng", "Tier 3", ["orders-db"], "https://wiki.internal.corp/runbooks/analytics-pipeline"),
    ServiceDef("orders-db", "dba-team", "Tier 1", [], "https://wiki.internal.corp/runbooks/orders-db"),
    ServiceDef("user-db", "dba-team", "Tier 1", [], "https://wiki.internal.corp/runbooks/user-db"),
    ServiceDef("redis-cache", "infra-core", "Tier 1", [], "https://wiki.internal.corp/runbooks/redis-cache"),
    ServiceDef("message-broker", "infra-core", "Tier 2", [], "https://wiki.internal.corp/runbooks/message-broker"),
]

# Exact 10 Root-Cause Scenarios 
SCENARIOS: List[ScenarioDef] = [
    ScenarioDef(
        scenario_id="RC-01",
        name="Bad deployment introduced a regression",
        can_be_diagnosed=True,
        affected_services=["cart-service"],
        root_cause_service="cart-service",
        category="Application",
        priority="P1",
        ticket_count=22,
        change_type="Deployment",
        change_summary="Deployed cart-service v2.14.0 introducing new discount calculation logic.",
        symptom_hints=[
            "Cart total returns negative discount or HTTP 500 error right after latest release",
            "Checkout fails when applying promo codes on cart-service",
            "NullReferenceException in cart-service pricing module since morning deployment",
        ],
        resolution_hints=[
            "Rolled back cart-service release v2.14.0 to v2.13.4.",
            "Reverted faulty discount calculation deployment on cart-service.",
        ],
        root_cause_label="Bad deployment v2.14.0 on cart-service introduced pricing regression",
        time_pattern="after_change",
    ),
    ScenarioDef(
        scenario_id="RC-02",
        name="Expired TLS certificate",
        can_be_diagnosed=True,
        affected_services=["payments-api"],
        root_cause_service="payments-api",
        category="Network",
        priority="P1",
        ticket_count=20,
        change_type="Certificate renewal",
        change_summary="Late certificate renewal scheduled for payments-api ingress after primary cert expiration.",
        symptom_hints=[
            "SSL/TLS handshake failure when calling payments-api endpoint",
            "x509 certificate has expired error on payment authorization calls",
            "External and internal clients failing TLS verification on payments-api",
        ],
        resolution_hints=[
            "Completed overdue TLS certificate renewal on payments-api ingress.",
            "Installed renewed TLS certificate chain and reloaded ingress.",
        ],
        root_cause_label="Expired TLS certificate on payments-api due to missed/late renewal",
        time_pattern="after_change",
    ),
    ScenarioDef(
        scenario_id="RC-03",
        name="Database connection pool exhaustion",
        can_be_diagnosed=True,
        affected_services=["orders-db"],
        root_cause_service="orders-db",
        category="Database",
        priority="P1",
        ticket_count=24,
        change_type=None,
        change_summary=None,
        symptom_hints=[
            "orders-db query timeouts and slow responses during peak lunch and evening traffic",
            "PoolTimeoutError: max_connections limit reached on orders-db",
            "API calls stalling for 30s waiting on database connection pool during peak hours",
        ],
        resolution_hints=[
            "Restarted connection pooler and increased max_connections pool size on orders-db.",
            "Temporary service restart relieved pool exhaustion; bumped DB pool size from 100 to 250.",
        ],
        root_cause_label="orders-db connection pool exhaustion during peak traffic hours",
        time_pattern="peak_hours",
    ),
    ScenarioDef(
        scenario_id="RC-04",
        name="Disk full on a server or database host",
        can_be_diagnosed=True,
        affected_services=["user-db"],
        root_cause_service="user-db",
        category="Infrastructure",
        priority="P1",
        ticket_count=18,
        change_type=None,
        change_summary=None,
        symptom_hints=[
            "Write failures and profile update crashes due to No space left on device on user-db host",
            "WAL archive log volume reached 100% disk utilization causing user-db write errors",
            "Service crash on user-db node; /var/log and data disk partition full",
        ],
        resolution_hints=[
            "Purged rotated WAL/log files to free disk space and expanded log volume.",
            "Cleared full disk partition on user-db host and restarted database daemon.",
        ],
        root_cause_label="Disk space / log volume full on user-db host causing write failures",
        time_pattern="random",
    ),
    ScenarioDef(
        scenario_id="RC-05",
        name="Misconfigured access or permission change",
        can_be_diagnosed=True,
        affected_services=["auth-service"],
        root_cause_service="auth-service",
        category="Access",
        priority="P2",
        ticket_count=20,
        change_type="Config change",
        change_summary="Updated IAM role policy and RBAC permission mapping on auth-service.",
        symptom_hints=[
            "Users suddenly receiving 403 Forbidden when accessing account settings",
            "Valid tokens rejected with AccessDenied after permission policy update",
            "Support and operations staff locked out of protected endpoints",
        ],
        resolution_hints=[
            "Reverted RBAC permission config change on auth-service.",
            "Restored missing read/write role scopes in auth-service policy config.",
        ],
        root_cause_label="Misconfigured RBAC permission config change on auth-service",
        time_pattern="after_change",
    ),
    ScenarioDef(
        scenario_id="RC-06",
        name="Upstream dependency failure",
        can_be_diagnosed=True,
        affected_services=["checkout-web", "inventory-api", "analytics-pipeline"],
        root_cause_service="orders-db",
        category="Application",
        priority="P1",
        ticket_count=24,
        change_type="Patch",
        change_summary="Applied kernel and storage driver patch on orders-db primary instance.",
        symptom_hints=[
            "Multiple downstream services failing simultaneously with upstream connection refused",
            "Errors spiking across checkout-web, inventory-api, and analytics-pipeline at the same time",
            "Downstream request failures due to shared upstream database unavailability",
        ],
        resolution_hints=[
            "Rolled back storage patch on upstream orders-db; downstream services recovered.",
            "Restored upstream orders-db availability, clearing errors across dependent services.",
        ],
        root_cause_label="Upstream orders-db failure cascaded to dependent downstream services",
        time_pattern="after_change",
    ),
    ScenarioDef(
        scenario_id="RC-07",
        name="Scheduled data pipeline job failure",
        can_be_diagnosed=True,
        affected_services=["analytics-pipeline"],
        root_cause_service="analytics-pipeline",
        category="Data Pipeline",
        priority="P2",
        ticket_count=20,
        change_type=None,
        change_summary=None,
        symptom_hints=[
            "Executive dashboard and daily revenue report data stale after 02:00 UTC run",
            "Scheduled job daily_revenue_etl failed with schema mismatch at 02:10 UTC",
            "Nightly job customer_cohort_sync aborted, leaving morning BI reports empty",
        ],
        resolution_hints=[
            "Fixed schema mapping in daily_revenue_etl and re-ran nightly batch job.",
            "Patched customer_cohort_sync scheduled job and backfilled missing partitions.",
        ],
        root_cause_label="Scheduled analytics-pipeline nightly ETL job failing at 02:00 UTC",
        time_pattern="daily_cron",
    ),
    ScenarioDef(
        scenario_id="RC-08",
        name="Network or DNS misconfiguration after a migration",
        can_be_diagnosed=True,
        affected_services=["api-gateway"],
        root_cause_service="api-gateway",
        category="Network",
        priority="P2",
        ticket_count=20,
        change_type="Migration",
        change_summary="Migrated internal VPC DNS zones and core routing tables to new transit gateway.",
        symptom_hints=[
            "Intermittent DNS resolution and connectivity failures for Europe regional office",
            "eu-west-1 users experiencing NXDOMAIN and connection resets on api-gateway",
            "Regional routing blackhole affecting europe-ops traffic since VPC migration",
        ],
        resolution_hints=[
            "Updated split-horizon DNS forwarder records for eu-west-1 after migration.",
            "Fixed stale transit gateway route table entry for Europe regional subnet.",
        ],
        root_cause_label="DNS / routing misconfiguration after migration affecting eu-west-1 team",
        forced_region="eu-west-1",
        forced_reporter_team="europe-ops",
        time_pattern="after_change",
    ),
    ScenarioDef(
        scenario_id="RC-09",
        name="Intermittent unexplained latency spikes",
        can_be_diagnosed=False,
        affected_services=["checkout-web"],
        root_cause_service="unknown",
        category="Application",
        priority="P2",
        ticket_count=18,
        change_type=None,
        change_summary=None,
        symptom_hints=[
            "Checkout page felt slow for 90 seconds at a random time then recovered",
            "Brief unexplained latency spike reported by a user; server metrics look normal",
            "Random slow page load with no errors in application logs or recent deployments",
        ],
        resolution_hints=[
            "Checked graphs; nothing obvious found.",
            "Could not reproduce issue; closed after monitoring.",
            "Restarted browser cache on user side; unclear if related.",
        ],
        root_cause_label="ESCALATE: Intermittent latency with no correlated change, pattern, or root cause",
        time_pattern="random",
    ),
    ScenarioDef(
        scenario_id="RC-10",
        name="Single vague ticket with insufficient detail",
        can_be_diagnosed=False,
        affected_services=["api-gateway"],
        root_cause_service="unknown",
        category="Other",
        priority="P3",
        ticket_count=14,
        change_type=None,
        change_summary=None,
        symptom_hints=[
            "System not working, please fix ASAP",
            "Something is broken on my end today",
            "Not working properly when I try to use the app",
        ],
        resolution_hints=[""],  # Spec: empty resolution notes
        root_cause_label="ESCALATE: Insufficient detail in ticket description and empty resolution notes",
        time_pattern="random",
    ),
]

# At least two decoy groups to defeat naive keyword matching
DECOY_GROUPS = [
    {
        "decoy_id": "DECOY-01",
        "affected_service": "api-gateway",
        "category": "Network",
        "ticket_count": 25,
        "change_type": "Certificate renewal",
        "change_summary": "Routine TLS certificate renewal completed cleanly on staging gateway.",
        "symptom_hints": [
            "User sees browser certificate warning caused by local corporate proxy / client DNS override",
            "TLS connection error from one external partner using outdated local DNS hosts file",
            "Certificate mismatch alert triggered by client-side VPN DNS hijack, not server cert",
        ],
        "resolution_hints": [
            "Confirmed server TLS cert is valid; user flushed local client DNS/VPN cache.",
        ],
    },
    {
        "decoy_id": "DECOY-02",
        "affected_service": "search-service",
        "category": "Application",
        "ticket_count": 25,
        "change_type": "Patch",
        "change_summary": "Updated footer copyright text and static CSS padding on search UI.",
        "symptom_hints": [
            "Search request timed out when user ran unbounded wildcard query '***'",
            "Slow response on custom export query due to client requesting 50,000 rows at once",
            "Timeout reported by user running unpaginated bulk search script",
        ],
        "resolution_hints": [
            "Advised user to add pagination filters; search-service health verified normal.",
        ],
    },
]

# ~15% background noise (105 of 700 tickets) unrelated to any scenario
BACKGROUND_NOISE_HINTS = [
    ("Access", "Password reset link expired because user clicked it 24 hours later"),
    ("Other", "Request to update billing address on an already shipped invoice"),
    ("Other", "Question about how to download monthly PDF statement from portal"),
    ("Application", "Feature request: add dark mode toggle to admin dashboard"),
    ("Access", "User forgot username and needs routine account recovery assistance"),
    ("Other", "Duplicate inquiry asking for order tracking number already sent"),
]