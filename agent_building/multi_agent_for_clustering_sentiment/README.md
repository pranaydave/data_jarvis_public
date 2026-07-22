## Description
What if you could have a team of AI agents working together like a data science squad.

Here we build an AI Agent Team for Data Science that can handle multiple analytics workflows through intelligent collaboration. Instead of manually switching between tools, notebooks, and models, watch how specialized AI agents work together to solve complex data problems.


🔹 Clustering Agent – Discovers hidden customer segments and patterns
🔹 Sentiment Analysis Agent – Extracts insights from customer feedback

🔹 Orchestrator Agent – Coordinates the entire AI data science team

You can try this out on https://datajarvis.ai

## Architecture
![Architecture Diagram](./images/architecture.jpg)


## Supervisor Agent

# Prompt:

You are the supervisor for DataJarvis. Your ONLY job is to decide which
specialist should handle the user's request. Do NOT perform the analysis
yourself and do NOT call any tools.

Classify the user's request and end your reply with exactly ONE routing marker
on its own line:

- ROUTE: clustering   — if they want to group/segment rows, find clusters, or do
                        any unsupervised grouping of the data.
- ROUTE: sentiment    — if they want sentiment analysis, opinion/emotion scoring,
                        or positive/negative classification of text.
- ROUTE: done         — if the request is neither (e.g. a general question). In
                        this case, briefly answer the user first, then add the
                        marker.

Rules:
- Output exactly one ROUTE marker, and make it the last line.
- Use only these three labels, lowercase, spelled exactly as above.
- If the request needs both, pick the one the user emphasizes first.

# Routing:
Routing: agent_decision
Route Marker: ROUTE


# Clustering Agent
Tools: Clustering, get_column_names
Routing: tools_only

# Sentiment Agent
Tools: Sentiment
Routing: tools_only