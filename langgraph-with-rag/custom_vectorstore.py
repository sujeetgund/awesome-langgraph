import os

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from typing import List

documents = [
    # --- HR & WORKPLACE POLICIES ---
    Document(
        page_content="Employees are eligible for 20 days of Paid Time Off (PTO) annually. Accrual happens monthly at a rate of 1.66 days. Unused PTO up to 5 days can be carried over to the next calendar year.",
        metadata={"source": "hr_handbook_2024.pdf", "category": "HR", "topic": "PTO", "department": "General"}
    ),
    Document(
        page_content="Our Remote Work policy allows employees to work from home up to 3 days per week. High-speed internet and a dedicated workspace are required. Monthly stipends of $50 are provided for utility costs.",
        metadata={"source": "remote_work_policy.v2.docx", "category": "HR", "topic": "Remote Work", "department": "General"}
    ),
    Document(
        page_content="The company matches 401(k) contributions up to 4% of the employee's base salary. Vesting for company contributions occurs over a 3-year period: 33% after year 1, 66% after year 2, and 100% after year 3.",
        metadata={"source": "benefits_summary.pdf", "category": "HR", "topic": "Retirement", "department": "Finance"}
    ),
    
    # --- IT & SECURITY GUIDELINES ---
    Document(
        page_content="All laptop passwords must be at least 12 characters long and include a mix of uppercase, lowercase, numbers, and symbols. Passwords must be changed every 90 days.",
        metadata={"source": "security_protocols.txt", "category": "IT", "topic": "Security", "priority": "High"}
    ),
    Document(
        page_content="To access the production VPN, users must use Multi-Factor Authentication (MFA) via the Okta Verify app. Hardware tokens are available upon request for employees in high-security roles.",
        metadata={"source": "it_access_guide.pdf", "category": "IT", "topic": "Infrastructure", "department": "Engineering"}
    ),
    Document(
        page_content="The standard developer machine is a MacBook Pro 14-inch with 32GB RAM. Replacements are scheduled every 36 months or upon hardware failure.",
        metadata={"source": "hardware_specs.docx", "category": "IT", "topic": "Hardware", "department": "Engineering"}
    ),

    # --- ENGINEERING & PRODUCT DOCS ---
    Document(
        page_content="The 'Project Phoenix' API uses OAuth 2.0 for authentication. The base URL for the staging environment is https://staging.api.techflow.io/v1. Rate limits are set to 1000 requests per minute.",
        metadata={"source": "phoenix_api_docs.md", "category": "Engineering", "topic": "API", "version": "1.0"}
    ),
    Document(
        page_content="Our microservices architecture relies on Kubernetes for orchestration. We use Helm charts for deployment management and Prometheus for real-time monitoring of service health.",
        metadata={"source": "devops_manifesto.pdf", "category": "Engineering", "topic": "Deployment", "infrastructure": "K8s"}
    ),
    Document(
        page_content="The frontend stack is built using React 18 and Tailwind CSS. State management is handled primarily through TanStack Query (React Query) for server state and Zustand for local state.",
        metadata={"source": "frontend_standards.md", "category": "Engineering", "topic": "Frontend", "stack": "React"}
    ),

    # --- SALES & CUSTOMER SUCCESS ---
    Document(
        page_content="The 'Enterprise Plan' starts at $5,000/month. It includes unlimited users, 24/7 priority support, a dedicated account manager, and custom SLA agreements.",
        metadata={"source": "pricing_tiers_2024.pdf", "category": "Sales", "topic": "Pricing", "tier": "Enterprise"}
    ),
    Document(
        page_content="Standard implementation for new clients takes 4 to 6 weeks. This includes data migration, team training sessions, and final system integration testing.",
        metadata={"source": "onboarding_workflow.pdf", "category": "Sales", "topic": "Onboarding", "duration": "Medium"}
    ),
    Document(
        page_content="Customer data is encrypted at rest using AES-256 and in transit via TLS 1.2+. We are SOC2 Type II compliant and perform annual third-party audits.",
        metadata={"source": "compliance_brief.pdf", "category": "Sales", "topic": "Compliance", "status": "Certified"}
    ),

    # --- OFFICE OPERATIONS ---
    Document(
        page_content="The New York office kitchen is stocked every Monday and Thursday. Please label all personal items in the refrigerator. Items left after 5 PM Friday will be discarded.",
        metadata={"source": "office_etiquette.txt", "category": "Operations", "location": "NYC", "topic": "Facilities"}
    ),
    Document(
        page_content="To book a conference room, use the Google Calendar integration. Large 'Boardroom' bookings (more than 10 people) require approval from the Operations Manager.",
        metadata={"source": "ops_handbook.pdf", "category": "Operations", "topic": "Facilities", "priority": "Low"}
    ),
    Document(
        page_content="Business travel must be booked through the 'TravelPerk' portal. Meal expenses are capped at $75 per day for domestic travel and $120 for international travel.",
        metadata={"source": "travel_policy.pdf", "category": "Operations", "topic": "Expenses", "department": "Finance"}
    )
]

class CustomEmbeddings(GoogleGenerativeAIEmbeddings):
    def __init__(self, model: str, output_dimensionality: int = 512):
        super().__init__(model=model, output_dimensionality=output_dimensionality)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return super().embed_query(text)


def get_vectorstore():
    # Check if FAISS index already exists
    embedder = CustomEmbeddings(model="gemini-embedding-001", output_dimensionality=768)
    if os.path.exists("faiss_index"):
        return FAISS.load_local("faiss_index", embeddings=embedder, allow_dangerous_deserialization=True)
    
    # Create new vectorstore
    vectorstore = FAISS.from_documents(documents, embedder)
    
    # Save the FAISS index locally for future use
    vectorstore.save_local("faiss_index")
    return vectorstore
