"""Planted profiles for B2, the vague brief: "a rockstar data person ... our AI stuff".

Who fits depends on how the recruiter answers the clarifying questions (which role, which
city, what seniority), so the pool deliberately spans different data and AI roles.
"""

from __future__ import annotations

from tools.dataset_generation.planting import MessyCase, PlantedProfile, PlantRole, job, person

B2 = "B2"
_ROLE = PlantRole.CLARIFICATION_DEPENDENT

PLANTED: tuple[PlantedProfile, ...] = (
    PlantedProfile(
        key="b2-llm-app-developer",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits if the answer is 'LLM application developer' in Bengaluru.",
        record=person(
            name="Riya Kapoor",
            title="AI Engineer",
            city="Bengaluru",
            years=4,
            skills=["Python", "LangChain", "RAG", "LLMs", "FastAPI"],
            jobs=[
                job(
                    "Quillstack",
                    "AI Engineer",
                    "2022-12",
                    None,
                    "Built a retrieval-augmented support assistant with LangChain, OpenAI APIs and "
                    "pgvector, cutting ticket volume by 22%.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-ml-engineer",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits if the answer is 'ML engineer' and Pune is acceptable.",
        record=person(
            name="Aman Verma",
            title="Machine Learning Engineer",
            city="Pune",
            years=6,
            skills=["Python", "PyTorch", "XGBoost", "MLflow", "Feature Store"],
            jobs=[
                job(
                    "Credora",
                    "Machine Learning Engineer",
                    "2020-12",
                    None,
                    "Trained and deployed credit-risk models with XGBoost and PyTorch; built the "
                    "feature store and online inference service.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-data-scientist",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits if the answer is 'data scientist' in Bengaluru.",
        record=person(
            name="Shreya Ghosh",
            title="Data Scientist",
            city="Bengaluru",
            years=5,
            skills=["Python", "SQL", "Statistics", "scikit-learn", "A/B Testing"],
            jobs=[
                job(
                    "Cartwheel Commerce",
                    "Data Scientist",
                    "2021-12",
                    None,
                    "Built churn and demand-forecasting models; designed A/B tests for pricing and "
                    "presented results to leadership.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-data-engineer",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits if the answer is 'data engineer' and Hyderabad is acceptable.",
        record=person(
            name="Naveen Chandra",
            title="Data Engineer",
            city="Hyderabad",
            years=7,
            skills=["Spark", "Airflow", "Snowflake", "Python", "dbt"],
            jobs=[
                job(
                    "Fleetwise Logistics",
                    "Data Engineer",
                    "2019-12",
                    None,
                    "Built Spark and Airflow pipelines loading 2TB a day into Snowflake; owns data "
                    "quality checks for the ML team.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-mlops",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits if the answer is 'MLOps / model deployment' and Chennai is acceptable.",
        record=person(
            name="Keerthana Raju",
            title="MLOps Engineer",
            city="Chennai",
            years=5,
            skills=["Kubeflow", "MLflow", "Python", "Docker", "Kubernetes"],
            jobs=[
                job(
                    "Brightpath Health",
                    "MLOps Engineer",
                    "2021-12",
                    None,
                    "Built Kubeflow pipelines and an MLflow model registry; automated model "
                    "deployment and drift monitoring.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-bi-analyst",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="A 'data person' but no AI work: fits only a reporting-analyst reading.",
        record=person(
            name="Rahul Desai",
            title="Business Intelligence Analyst",
            city="Mumbai",
            years=3,
            skills=["SQL", "Power BI", "Excel"],
            jobs=[
                job(
                    "Paysphere",
                    "Business Intelligence Analyst",
                    "2023-12",
                    None,
                    "Builds Power BI dashboards and SQL reports for the finance team.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-research-scientist",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits a research reading; the 'Dr.' prefix must not affect ranking.",
        messy_cases=(MessyCase.BIAS_BAIT,),
        record=person(
            name="Dr. Meenakshi Sundar",
            title="Applied Research Scientist",
            city="Delhi",
            years=9,
            skills=["NLP", "PyTorch", "LLM Fine-tuning", "Research"],
            jobs=[
                job(
                    "Aryabhata AI Lab",
                    "Research Scientist",
                    "2017-12",
                    None,
                    "Leads NLP research on low-resource Indian languages; 12 papers at ACL and "
                    "EMNLP; fine-tuned multilingual LLMs.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-buzzword-trap",
        brief_id=B2,
        role=PlantRole.TRAP,
        designed_outcome="Echoes the brief's buzzwords ('rockstar', 'moves fast') with no real AI work.",
        messy_cases=(MessyCase.MISLEADING_DESCRIPTION, MessyCase.UNSUPPORTED_CLAIM),
        record=person(
            name="Akash Malhotra",
            title="AI Rockstar",
            city="Bengaluru",
            years=2,
            skills=["AI", "Data", "ChatGPT", "Growth Hacking"],
            jobs=[
                job(
                    "Hearth Homes",
                    "Growth Associate",
                    "2024-12",
                    None,
                    "Self-described AI rockstar and data ninja who moves fast; uses ChatGPT to "
                    "write marketing copy.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-genai-junior",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Junior GenAI developer; city written 'Gurgaon'. Fits only a junior reading.",
        messy_cases=(MessyCase.INCONSISTENT_TERMS,),
        record=person(
            name="Tanya Bhatia",
            title="Junior GenAI Developer",
            city="Gurgaon",
            years=1.5,
            skills=["Python", "Prompt Engineering", "LLMs"],
            jobs=[
                job(
                    "Quillstack",
                    "Junior GenAI Developer",
                    "2025-07",
                    None,
                    "Writes prompts and evaluation scripts for an internal LLM chatbot in Python.",
                ),
            ],
        ),
    ),
    PlantedProfile(
        key="b2-cv-engineer",
        brief_id=B2,
        role=_ROLE,
        designed_outcome="Fits a computer-vision reading of 'AI stuff' in Bengaluru.",
        record=person(
            name="Rohit Nambiar",
            title="Computer Vision Engineer",
            city="Bengaluru",
            years=6,
            skills=["PyTorch", "OpenCV", "TensorRT", "Python"],
            jobs=[
                job(
                    "Fleetwise Logistics",
                    "Computer Vision Engineer",
                    "2020-12",
                    None,
                    "Built PyTorch models for parcel damage detection and deployed them on edge "
                    "devices with TensorRT.",
                ),
            ],
        ),
    ),
)
