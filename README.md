# Executor Fabric

**An integrated system for building, testing, and orchestrating complex AI workflows and agent execution pipelines.**

Executor Fabric provides a unified framework designed to simplify the process of developing, executing, and validating complex, multi-step AI workflows and agent execution pipelines. It combines robust core services, sophisticated prompt management utilities, and specific tool integration capabilities to turn abstract agent goals into actionable, deterministic workflows.

## ✨ Features

*   **AI Workflow Orchestration:** Tools for defining, managing, and executing complex, multi-agent workflows with built-in session management and control.
*   **Dynamic Prompt Engineering:** Utilities for building complex prompts through organized prompt graphs and guides, ensuring high-quality instruction for LLMs.
*   **Tool Integration:** Built-in interfaces for integrating specialized AI tools (e.g., video generation, SVG drawing) into the execution pipeline.
*   **Core Execution Primitives:** Robust core modules handling file operations, data chunking, mathematical operations, and backend abstractions.
*   **Rigorous Testing Suite:** Comprehensive test infrastructure (`tests/`) to ensure the reliability and predictable execution of all workflow components and agent logic.
*   **Workflow Documentation:** Mechanism for documenting the flow of operators and execution steps within the system.

## ⚙️ Setup & Installation

Executor Fabric is structured as a containerized system.

### Prerequisites

*   Docker (for building and running the environment)
*   Node.js (if utilizing `package.json` scope)

### Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/jsloprey198/executor-fabric.git
    cd executor-fabric
    ```

2.  **Container Setup (Recommended):**
    The project includes a `Dockerfile` for consistent environment setup:
    ```bash
    docker build -t executor-fabric .
    ```

3.  **Run the System:**
    To start the development or execution environment via Docker:
    ```bash
    docker run --rm -it executor-fabric /bin/bash
    ```

For development and testing specific agents or workflows, detailed setup instructions must be referenced in the associated test modules and workflow documentation.

## 📚 API and Core Modules

The architecture is organized around several key layers:

### Core Services (`src/core`)
These modules manage the fundamental operations of the execution environment:
*   **`session_manager.py`**: Handles session and state management for running agents.
*   **`backend_abstractions.py`**: Defines core backend strategies for tool usage and response handling.
*   **`file_operations.py`**: Manages reading, writing, and general file handling within the execution environment.
*   **`chunker.py`**: Implements routines for efficiently breaking down large inputs or data for model consumption.

### Prompt & Workflow (`src/prompt`)
Modules dedicated to managing the quality and structure of agent instructions:
*   **`prompt_builder.py`**: Tools for constructing complex prompts from variable inputs.
*   **`promptise_guide.py`**: Guidance resources for expert prompt engineering within the system.
*   **`prompt_graph_hooks.py`**: Defines the structure and linkages of prompt-driven workflows.

### Tools & Physics (`src/tools` & `src/math`)
Integration points for specialized functions:
*   **`video_gen_tool.py`**: Interface for generating media assets.
*   **`svg_drawer.py`**: Tools for creating visual representations dynamically.
*   **`color_transformations.py`**: Utilities for manipulating color and visual states.
*   **`mx_quant_linear.py`**: Mathematical functions supporting optimization and linear operations in the workflow.

## 🚀 Getting Started

To integrate Executor Fabric into your AI project:

1.  **Define Workflow:** Use the prompt system (`prompt_builder`, `prompt_graph_hooks`) to structure your high-level workflow definitions.
2.  **Implement Agents:** Define specialized tasks that utilize the capabilities provided by the tool suite (`src/tools/`).
3.  **Test Execution:** Utilize the dedicated testing suite (located in `tests/`) to verify the integrity and correct execution of agent interactions and runtime protocol adherence.
4.  **Session Management:** Initiate all execution through the centralized session manager to maintain state and traceability.