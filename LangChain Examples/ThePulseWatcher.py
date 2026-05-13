import os
import glob
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv

from pydantic import BaseModel
from typing import List, Literal, TypedDict

from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

from langchain_core.prompts import ChatPromptTemplate

from langgraph.graph import StateGraph, END


# LOAD ENV VARIABLES

env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

provider = os.getenv("LLM_PROVIDER")
api_key = os.getenv("LLM_API_KEY")
model_name = os.getenv("LLM_MODEL")


# INITIALIZE LLM

llm_providers = {

    "openai": lambda: ChatOpenAI(
        api_key=api_key,
        model=model_name,
        temperature=0.3
    ),

    "groq": lambda: ChatGroq(
        api_key=api_key,
        model_name=model_name,
        temperature=0.3
    )
}

if provider not in llm_providers:
    raise ValueError(f"Unsupported provider: {provider}")

llm = llm_providers[provider]()


# BASE DIRECTORY

BASE_PATH = r"D:\SashiAIAgentsModules\SASHI_AI_AGENTS\LangChain Examples"


# FILE LOADER

def get_latest_file(prefix):

    files = glob.glob(
        os.path.join(BASE_PATH, f"{prefix}*.xlsx")
    )

    return max(files, key=os.path.getctime) if files else None


# PYDANTIC SCHEMAS

class DevItem(BaseModel):

    item: str

    cat: Literal[
        "Feature",
        "Bug",
        "Infrastructure",
        "Blocker"
    ]

    conf: int

    summary: str


class DevResponse(BaseModel):

    items: List[DevItem]


class JiraItem(BaseModel):

    id: str

    cat: Literal[
        "Feature",
        "Bug",
        "Infrastructure",
        "Blocker"
    ]

    status: str

    priority: str

    aging: bool


class JiraResponse(BaseModel):

    items: List[JiraItem]


class RiskItem(BaseModel):

    severity: Literal[
        "Green",
        "Yellow",
        "Red"
    ]

    issue: str


class WatchdogResponse(BaseModel):

    risks: List[RiskItem]

    overall_health: Literal[
        "Green",
        "Yellow",
        "Red"
    ]


# STATE

class AgentState(TypedDict):

    dev_data: dict

    jira_data: dict

    watchdog_data: dict

    final_report: str


# NODE 1 — DEVELOPER PROCESSOR

def dev_processor_node(state):

    file_path = get_latest_file("Developer Inputs")

    if not file_path:
        raise FileNotFoundError(
            "Developer Inputs file not found"
        )

    df = pd.read_excel(file_path)

    raw_text = df.to_string()


    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a Technical Program Manager.

            Your responsibility:
            Analyze engineering updates for stakeholder reporting.

            Tasks:

            - Parse engineering updates
            - Categorize work:
              Feature, Bug, Infrastructure, Blocker
            - Assess confidence score (1-5)
            - Generate concise technical summaries

            Return structured output only.
            """
        ),

        (
            "human",
            """
            Developer Updates:

            {input}
            """
        )
    ])


    structured_llm = llm.with_structured_output(
        DevResponse
    )

    chain = prompt | structured_llm

    response = chain.invoke({

        "input": raw_text
    })


    return {

        "dev_data": response.model_dump()
    }


# NODE 2 — JIRA PROCESSOR

def jira_processor_node(state):

    file_path = get_latest_file("Jira Inputs")

    if not file_path:
        raise FileNotFoundError(
            "Jira Inputs file not found"
        )

    df = pd.read_excel(file_path)

    raw_text = df.to_string()


    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a Technical Program Manager.

            Your responsibility:
            Audit Jira delivery tracking data.

            Tasks:

            - Extract ticket details
            - Detect delivery risks
            - Detect aging items
            - Categorize delivery work

            Return structured output only.
            """
        ),

        (
            "human",
            """
            Jira Data:

            {input}
            """
        )
    ])


    structured_llm = llm.with_structured_output(
        JiraResponse
    )

    chain = prompt | structured_llm

    response = chain.invoke({

        "input": raw_text
    })


    return {

        "jira_data": response.model_dump()
    }


# NODE 3 — WATCHDOG

def watchdog_node(state):

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a Senior Delivery Risk Manager.

            Responsibilities:

            - Cross-check developer updates
            - Cross-check Jira system data
            - Detect delivery inconsistencies
            - Detect blockers
            - Detect execution risks
            - Assign overall delivery health

            Rules:

            RED:
            - Developer says complete
            - Jira says not started

            YELLOW:
            - Confidence below 3
            - Priority High

            RED:
            - Any blocker mentioned
            """
        ),

        (
            "human",
            """
            Developer Data:
            {dev_data}

            Jira Data:
            {jira_data}
            """
        )
    ])


    structured_llm = llm.with_structured_output(
        WatchdogResponse
    )

    chain = prompt | structured_llm

    response = chain.invoke({

        "dev_data": state["dev_data"],
        "jira_data": state["jira_data"]
    })


    return {

        "watchdog_data": response.model_dump()
    }


# NODE 4 — EXECUTIVE REPORT

def executive_editor_node(state):

    prompt = ChatPromptTemplate.from_messages([

        (
            "system",
            """
            You are a Technical Program Manager
            preparing a stakeholder delivery update.

            Tone:
            - Mid-executive
            - Professional
            - Data-oriented
            - Concise
            - Risk-aware

            Generate a professional markdown report.

            Sections:

            1. Executive Summary

            2. Key Deliverables

            3. Delivery Risks

            4. Next Steps

            Translate technical language into
            stakeholder-friendly communication.
            """
        ),

        (
            "human",
            """
            Developer Analysis:
            {dev_data}

            Jira Analysis:
            {jira_data}

            Risk Findings:
            {watchdog_data}
            """
        )
    ])


    chain = prompt | llm

    response = chain.invoke({

        "dev_data": state["dev_data"],
        "jira_data": state["jira_data"],
        "watchdog_data": state["watchdog_data"]
    })


    return {

        "final_report": response.content
    }


# LANGGRAPH WORKFLOW

workflow = StateGraph(AgentState)


workflow.add_node(
    "dev_processor",
    dev_processor_node
)

workflow.add_node(
    "jira_processor",
    jira_processor_node
)

workflow.add_node(
    "watchdog",
    watchdog_node
)

workflow.add_node(
    "executive_editor",
    executive_editor_node
)


workflow.set_entry_point(
    "dev_processor"
)

workflow.add_edge(
    "dev_processor",
    "jira_processor"
)

workflow.add_edge(
    "jira_processor",
    "watchdog"
)

workflow.add_edge(
    "watchdog",
    "executive_editor"
)

workflow.add_edge(
    "executive_editor",
    END
)


graph = workflow.compile()


# EXECUTE AGENT

result = graph.invoke({})


# FINAL EXECUTIVE REPORT OUTPUT

print("\n========================================")
print("EXECUTIVE DELIVERY SUMMARY")
print("========================================\n")

print(result["final_report"])