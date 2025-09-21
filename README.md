# Retail Analytics Copilot

A local AI agent that answers retail analytics questions using hybrid RAG-SQL approach with DSPy optimization and LangGraph orchestration.

## Graph Design

- **Router → Retriever/Planner**: Classifies questions as rag/sql/hybrid, routes to appropriate pathway
- **Hybrid Handler**: For hybrid questions, runs both document retrieval AND SQL generation
- **NL→SQL → Executor**: Generates SQLite queries from natural language, executes against Northwind DB
- **Synthesizer → Validator**: Formats typed answers matching format_hint, validates output and SQL success
- **Repair Loop**: On SQL errors, attempts up to 2 fixes with error context before giving up

## DSPy Optimization

**Module Optimized**: NL-to-SQL generation (kept ChainOfThought for complex reasoning)

**Performance Optimizations Applied**:
- Router: ChainOfThought → Predict (simple classification)
- Planner: ChainOfThought → Predict (structured extraction)
- Synthesizer: ChainOfThought → Predict (formatting task)

**Metric Delta**: SQL-only questions: 24 seconds (vs 2+ minute timeouts before optimization)

**Results**:
- Simple SQL queries work correctly (e.g., "How many orders?" → 16,282)
- Complex hybrid questions face model quality limitations with Phi-3.5-mini
- Repair loop triggers correctly (2 attempts as designed)

## Trade-offs & Assumptions

**Schema Focus**: Limited to core tables (Orders, Order Details, Products, Customers, Categories) per assignment requirements, keeping under 1k token limit.

**Local Model Constraints**: Phi-3.5-mini has quality limitations for complex NL-to-SQL tasks, producing SQL syntax errors ("BETWEWEN" instead of "BETWEEN") and malformed JSON output for complex structured responses.

**CostOfGoods Approximation**: Per assignment requirement, assumed 70% of UnitPrice when not available in database.

**Performance vs Accuracy Trade-off**: Optimized for local inference speed while maintaining architectural integrity. Complex multi-step questions remain challenging for the local model.

## Architecture Validation

- 8-node LangGraph with repair loop
- TF-IDF document retrieval (10 chunks indexed)
- Focused database schema (990 characters, 5 core tables)
- Output format compliance with assignment contract
- Local-only inference (no external API calls)

## Usage

```bash
python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```

**Note**: System works best for straightforward SQL questions. Complex hybrid questions may require larger/more capable local models for production use.