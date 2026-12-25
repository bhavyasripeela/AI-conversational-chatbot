# AutoPilot AI 
### Don't just ask AI. Get things done with AI.

**AutoPilot AI** is an actively developed, task-oriented AI assistant designed to go beyond traditional conversational chatbots.

The goal is to build an intelligent multi-agent system that can understand complex user requests, break them into manageable tasks, research information, analyse results, coordinate specialised agents, and eventually execute approved actions.

Rather than simply generating responses, AutoPilot AI aims to help users move from **instructions to outcomes**.

>  **Project Status:** Under Active Development  
> This project is being built incrementally, with a focus on modular architecture, reliable agent orchestration, practical AI engineering, and responsible tool execution.

---

##  Vision

Build a universal AI assistant capable of:

- Understanding natural-language instructions.
- Breaking complex requests into structured plans.
- Delegating tasks to specialised AI agents.
- Conducting web research and extracting useful information.
- Analysing gathered information and producing meaningful insights.
- Generating structured documents and reports.
- Executing user-approved actions through tools.
- Retaining useful context across interactions.

The long-term objective is to create an assistant that doesn't just answer questions but helps complete real-world tasks.

---

##  Architecture

AutoPilot AI is being developed using a modular, provider-independent architecture.

### Planned multi-agent system

| Component | Responsibility | Status |
|---|---|---|
| Planner Agent | Converts user requests into structured task plans | Implemented |
| Research Agent | Searches the web, extracts content and generates research reports | Implemented |
| Orchestrator | Coordinates agents and manages task dependencies | In Progress |
| Analysis Agent | Analyses information and identifies insights | Planned |
| Execution Agent | Performs approved actions using tools | Planned |
| Document Agent | Generates structured documents and reports | Planned |
| Review Agent | Reviews outputs for quality and completeness | Planned |
| Memory System | Retains useful context and supports retrieval | Planned |

### System design

```text
                 USER REQUEST
                      |
                      v
                PLANNER AGENT
                      |
                TASK BREAKDOWN
                      |
                      v
                 ORCHESTRATOR
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       RESEARCH    ANALYSIS    DOCUMENT
        AGENT       AGENT       AGENT
          |           |           |
          +-----------+-----------+
                      |
                      v
               RESULT REVIEW
                      |
                      v
               FINAL RESPONSE
                      |
                      v
             USER-APPROVED ACTIONS
```

*The architecture represents the intended system design. Not all agents and integrations are implemented yet.*

---

##  Current Implementations

### 1. Multi-LLM Provider Architecture
- Modular LLM provider interface.
- Groq integration as the primary provider.
- Gemini integration retained as an alternative.
- Ollama integration for optional local model support.
- Centralised provider selection and configuration.
- Typed error handling for authentication, quota, timeout and connection failures.

### 2. Planner Agent
- Converts natural-language requests into structured plans.
- Breaks goals into individual tasks.
- Assigns priorities and dependencies.
- Suggests appropriate agents for tasks.
- Validates task dependencies and detects cycles.

### 3. Research Agent
- Web search using DuckDuckGo search infrastructure.
- Webpage extraction and content processing.
- Source validation and URL deduplication.
- Evidence-based research report generation.
- Source attribution and reference preservation.
- Handles failed webpage extraction with snippet-based fallbacks.
- Includes safeguards against untrusted webpage instructions.

### 4. Orchestration Foundation
- Dependency-aware task scheduling.
- Priority-based task selection.
- Task lifecycle management.
- Dependency failure propagation.
- Support for partial task completion.
- Offline unit tests for scheduler behaviour.

---

##  Technology Stack

| Area | Technologies |
|---|---|
| Language | Python |
| LLM Integration | Groq, Google Gemini, Ollama |
| Search | DuckDuckGo Search |
| Web Extraction | HTTPX, BeautifulSoup |
| Data Validation | Pydantic / structured validation |
| Testing | Python unittest |
| Backend API | FastAPI — Planned |
| Frontend | React, Tailwind CSS — Planned |
| Memory & Retrieval | Embeddings, Vector Database, RAG — Planned |
| Deployment | Docker and Cloud Deployment — Planned |

---

## 🗺️ Development Roadmap

AutoPilot AI is being developed in incremental phases.

- [x] **Phase 1 — Foundation**
  - Modular LLM provider architecture
  - Provider configuration
  - Conversational chatbot foundation
  - Planner Agent

- [x] **Phase 2 — Research Intelligence**
  - Search provider integration
  - Webpage extraction
  - Evidence processing
  - Research report generation
  - Error handling and source validation

- [ ] **Phase 3 — Multi-Agent Orchestration**
  - Task scheduler
  - Agent registry
  - Research agent integration
  - Multi-agent coordination
  - Dependency-aware execution
  - Result consolidation

- [ ] **Phase 4 — Execution Agent**
  - Tool integration
  - Action execution
  - Human approval workflows
  - Execution safety and permissions

- [ ] **Phase 5 — Memory & Context**
  - Conversation memory
  - Long-term context retention
  - Embedding generation
  - Vector database integration
  - Retrieval-Augmented Generation (RAG)

- [ ] **Phase 6 — Backend Development**
  - FastAPI integration
  - REST APIs
  - Session management
  - Streaming responses
  - Backend testing

- [ ] **Phase 7 — Frontend Development**
  - React interface
  - Tailwind CSS
  - Agent activity tracking
  - Task progress visualisation
  - Interactive assistant experience

- [ ] **Phase 8 — Production Readiness**
  - Security improvements
  - Comprehensive testing
  - Dockerisation
  - Deployment
  - Documentation and demonstrations

---

##  Development Principles

The project follows a few important engineering principles:

- **Modularity:** Each agent and provider should have a clear responsibility.
- **Provider Independence:** The system should not depend on a single LLM provider.
- **Reliability:** Validate outputs, handle failures and test components independently.
- **Transparency:** Preserve research sources and make task progress understandable.
- **Human-in-the-Loop:** Require user approval for sensitive or consequential actions.
- **Incremental Development:** Build, test and validate each component before expanding the architecture.

---

## 🚀 Running Locally

Clone the repository:

```bash
git clone <repository-url>
cd <project-directory>
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your environment variables in a local `.env` file:

```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
```

Never commit API keys or other secrets to version control.

Run the Research Agent:

```bash
python research_agent.py
```

*Additional execution workflows and interfaces are being developed.*

---

##  About the Project

AutoPilot AI is an independent AI engineering project focused on exploring practical applications of:

- Large Language Models (LLMs)
- AI Agents and Multi-Agent Systems
- Agent Orchestration
- Web Research and Information Retrieval
- Retrieval-Augmented Generation (RAG)
- Backend Engineering and AI Application Development

**Built as a continuous learning and engineering project.**

*Work in progress — building towards a more capable, reliable and useful AI assistant.*
