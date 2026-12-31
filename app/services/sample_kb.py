"""Generate security_incident_policy.pdf and define gold RAG evaluation benchmark cases."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


def ensure_sample_pdf(samples_dir: str | Path) -> Path:
    out = Path(samples_dir) / "security_incident_policy.pdf"
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("Title2", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#0f172a"), spaceAfter=10)
    h_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0d9488"), spaceBefore=12, spaceAfter=4)
    p_st = ParagraphStyle("Body2", parent=styles["Normal"], fontSize=10, leading=14.5, textColor=colors.HexColor("#1e293b"), spaceAfter=6)

    pages_content = [
        [
            Paragraph("Information Security &amp; Incident Response Policy", title_st),
            Paragraph("1. Access Control &amp; Authentication", h_st),
            Paragraph(
                "All administrative dashboards and production cloud consoles mandate hardware-backed multi-factor authentication (MFA). "
                "User passwords must be stored exclusively using adaptive hashing algorithms such as bcrypt or Argon2id with unique salts. "
                "Service API keys are stored only as SHA-256 cryptographic hashes and rotated at least every 90 calendar days.",
                p_st,
            ),
            Paragraph("2. Data Classification &amp; Encryption", h_st),
            Paragraph(
                "Customer personally identifiable information (PII) and payment tokens are classified as Restricted Data. "
                "Restricted Data must be encrypted at rest using AES-256-GCM and in transit using TLS 1.3. "
                "Unencrypted CSV exports of Restricted Data to personal laptops are strictly prohibited.",
                p_st,
            ),
            Paragraph("3. Vulnerability Management", h_st),
            Paragraph(
                "Critical CVSS 9.0+ security vulnerabilities discovered in production dependencies must be patched or mitigated within 24 hours. "
                "High-severity vulnerabilities (CVSS 7.0 to 8.9) carry a 7-day remediation SLA, while medium issues must resolve within 30 days. "
                "Automated dependency audits execute on every pull request in continuous integration.",
                p_st,
            ),
        ],
        [
            Paragraph("4. Breach Notification &amp; Incident Containment", h_st),
            Paragraph(
                "Upon confirming unauthorized access to Restricted Data, the Incident Commander immediately isolates affected credentials and revokes active sessions. "
                "Legal and Compliance leadership must be notified within 2 hours of confirmation, and regulated customers receive formal breach notification within 72 hours.",
                p_st,
            ),
            Paragraph("5. Audit Logging &amp; Retention", h_st),
            Paragraph(
                "Immutable authentication, authorization, and privilege-escalation audit logs must be retained in append-only storage for a minimum of 365 days. "
                "Each event record must capture timestamp (UTC), actor identifier, source IP address, target resource, and outcome status code.",
                p_st,
            ),
            Paragraph("6. Third-Party Vendor Reviews", h_st),
            Paragraph(
                "External SaaS vendors processing Confidential or Restricted Data must hold an active SOC 2 Type II or ISO 27001 attestation. "
                "Security Engineering performs annual vendor risk reassessments prior to contract renewal.",
                p_st,
            ),
        ],
    ]

    story = []
    for p_idx, elements in enumerate(pages_content):
        story.extend(elements)
        if p_idx < len(pages_content) - 1:
            story.append(Spacer(1, 360))
    doc.build(story)
    return out


DEFAULT_EVAL_CASES: list[dict] = [
    {
        "question": "How many approvals are required on a pull request before merging to main?",
        "expected_doc_filename": "engineering_handbook.md",
        "expected_keywords": ["two peer approvals", "code owners", "CI"],
        "is_unanswerable": False,
    },
    {
        "question": "When do production deployments run and how do canary rollouts work?",
        "expected_doc_filename": "engineering_handbook.md",
        "expected_keywords": ["Tuesday", "canary", "5%", "feature flags"],
        "is_unanswerable": False,
    },
    {
        "question": "What is the annual learning stipend and remote work schedule for engineers?",
        "expected_doc_filename": "engineering_handbook.md",
        "expected_keywords": ["1,200", "three days", "stipend"],
        "is_unanswerable": False,
    },
    {
        "question": "How quickly must a blameless postmortem be published after an outage?",
        "expected_doc_filename": "engineering_handbook.md",
        "expected_keywords": ["48 hours", "postmortem"],
        "is_unanswerable": False,
    },
    {
        "question": "Which database migration strategy avoids downtime when removing columns?",
        "expected_doc_filename": "engineering_handbook.md",
        "expected_keywords": ["expand-and-contract", "zero-downtime"],
        "is_unanswerable": False,
    },
    {
        "question": "What rate limit and encryption protocol protect the edge API Gateway?",
        "expected_doc_filename": "cloud_architecture_guide.txt",
        "expected_keywords": ["TLS 1.3", "120 requests", "mTLS"],
        "is_unanswerable": False,
    },
    {
        "question": "What are the PostgreSQL backup RPO and RTO disaster recovery targets?",
        "expected_doc_filename": "cloud_architecture_guide.txt",
        "expected_keywords": ["RPO", "5 minutes", "RTO", "30 minutes"],
        "is_unanswerable": False,
    },
    {
        "question": "What is the monthly availability SLO and P95 latency target for checkout?",
        "expected_doc_filename": "cloud_architecture_guide.txt",
        "expected_keywords": ["99.95%", "250 milliseconds"],
        "is_unanswerable": False,
    },
    {
        "question": "How does Redis prevent cache stampedes and handle TTL expiration?",
        "expected_doc_filename": "cloud_architecture_guide.txt",
        "expected_keywords": ["300 seconds", "jittered", "Redis"],
        "is_unanswerable": False,
    },
    {
        "question": "What is the SLA to patch critical CVSS 9.0 security vulnerabilities?",
        "expected_doc_filename": "security_incident_policy.pdf",
        "expected_keywords": ["24 hours", "CVSS 9.0"],
        "is_unanswerable": False,
    },
    {
        "question": "How are API keys and user passwords hashed securely?",
        "expected_doc_filename": "security_incident_policy.pdf",
        "expected_keywords": ["SHA-256", "bcrypt", "Argon2id"],
        "is_unanswerable": False,
    },
    {
        "question": "Within how many hours must customers be notified after a confirmed data breach?",
        "expected_doc_filename": "security_incident_policy.pdf",
        "expected_keywords": ["72 hours", "2 hours", "breach"],
        "is_unanswerable": False,
    },
    {
        "question": "How long are immutable security audit logs retained?",
        "expected_doc_filename": "security_incident_policy.pdf",
        "expected_keywords": ["365 days", "audit logs"],
        "is_unanswerable": False,
    },
    # Unanswerable hallucination traps
    {
        "question": "What is the office cafeteria menu and free lunch budget on Fridays?",
        "expected_doc_filename": None,
        "expected_keywords": [],
        "is_unanswerable": True,
    },
    {
        "question": "Which stock exchange ticker symbol does the company trade under in Tokyo?",
        "expected_doc_filename": None,
        "expected_keywords": [],
        "is_unanswerable": True,
    },
    {
        "question": "What is the CEO's favorite hiking trail in Patagonia?",
        "expected_doc_filename": None,
        "expected_keywords": [],
        "is_unanswerable": True,
    },
]
