"""
LangGraph orchestration for hybrid RAG-SQL agent.
Implements stateful graph with Router -> Tools -> Synthesis -> Validation flow.
Includes repair loop for SQL errors (max 2 attempts).
"""

from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END
import json

# State definition for the agent workflow
class AgentState(TypedDict):
    """Maintains state across graph nodes"""
    question: str
    format_hint: str
    route_type: str  # rag | sql | hybrid
    retrieved_docs: List[Dict]
    sql_query: str
    sql_results: Dict
    repair_count: int
    final_answer: Any
    citations: List[str]
    confidence: float
    explanation: str
    error: str
    constraints: str  # JSON string of extracted constraints
    needs_repair: bool  # Flag for repair loop

# Import required components
from agent.rag.retrieval import SimpleRetriever
from agent.tools.sqlite_tool import SQLiteTool
from agent.dspy_signatures import (
    RouterModule,
    NLToSQLModule,
    PlannerModule,
    SynthesizerModule,
    configure_ollama_lm
)


# Initialize components
retriever = SimpleRetriever()
db_tool = SQLiteTool()
router = RouterModule()
planner = PlannerModule()
nl_to_sql = NLToSQLModule()
synthesizer = SynthesizerModule()


# Node Implementations

def router_node(state: AgentState) -> AgentState:
    """Classify question type as rag, sql, or hybrid"""
    question = state["question"]

    try:
        route_type = router.forward(question)
        state["route_type"] = route_type
        print(f"[Router] Question classified as: {route_type}")
    except Exception as e:
        print(f"[Router] Error: {e}, defaulting to hybrid")
        state["route_type"] = "hybrid"

    return state


def retriever_node(state: AgentState) -> AgentState:
    """Search documents for relevant content"""
    question = state["question"]

    try:
        # Ensure retriever is initialized
        if not retriever.chunks:
            retriever.initialize()

        # Search documents
        results = retriever.search(question, k=3)
        state["retrieved_docs"] = results

        # Track citations
        citations = state.get("citations", [])
        for doc in results:
            citations.append(doc["id"])
        state["citations"] = list(set(citations))

        print(f"[Retriever] Found {len(results)} relevant documents")
    except Exception as e:
        print(f"[Retriever] Error: {e}")
        state["retrieved_docs"] = []

    return state


def planner_node(state: AgentState) -> AgentState:
    """Extract constraints (dates, KPIs, categories) from question"""
    question = state["question"]
    docs = state.get("retrieved_docs", [])

    try:
        # Build context from retrieved docs (keep compact per assignment requirement ≤1k tokens)
        doc_context = "\n".join([d["content"][:200] for d in docs[:2]]) if docs else ""

        # Extract constraints
        constraints = planner.forward(question, doc_context)
        state["constraints"] = json.dumps(constraints)

        print(f"[Planner] Extracted constraints: {constraints}")
    except Exception as e:
        print(f"[Planner] Error: {e}")
        state["constraints"] = "{}"

    return state


def nl_to_sql_node(state: AgentState) -> AgentState:
    """Generate SQL query from natural language"""
    question = state["question"]
    constraints = state.get("constraints", "{}")

    try:
        # Get database schema
        db_tool.connect()
        schema = db_tool.get_schema()

        # Generate SQL (focused schema with core tables)
        sql_query = nl_to_sql.forward(question, schema, constraints)
        state["sql_query"] = sql_query

        print(f"[NL-to-SQL] Generated query: {sql_query[:100]}...")
    except Exception as e:
        print(f"[NL-to-SQL] Error: {e}")
        state["sql_query"] = ""
        state["error"] = str(e)
    finally:
        db_tool.close()

    return state


def executor_node(state: AgentState) -> AgentState:
    """Execute SQL query and capture results"""
    sql_query = state.get("sql_query", "")

    if not sql_query:
        state["sql_results"] = {"error": "No SQL query to execute"}
        return state

    try:
        db_tool.connect()
        results = db_tool.execute_query(sql_query)
        state["sql_results"] = results

        # Track table citations
        citations = state.get("citations", [])
        # Extract table names from SQL (simple approach)
        sql_upper = sql_query.upper()
        for table in ["Orders", "Order Details", "Products", "Customers", "Categories"]:
            if table.upper() in sql_upper:
                citations.append(table)
        state["citations"] = list(set(citations))

        if results.get("error"):
            state["error"] = results["error"]
            print(f"[Executor] SQL error: {results['error']}")
        else:
            print(f"[Executor] Query returned {len(results.get('rows', []))} rows")
    except Exception as e:
        print(f"[Executor] Error: {e}")
        state["sql_results"] = {"error": str(e)}
        state["error"] = str(e)
    finally:
        db_tool.close()

    return state


def synthesizer_node(state: AgentState) -> AgentState:
    """Synthesize final answer from all available context"""
    question = state["question"]
    format_hint = state["format_hint"]

    # Build context from all sources
    context_parts = []

    # Add retrieved documents (compact for performance, ordered by relevance)
    if state.get("retrieved_docs"):
        docs = state["retrieved_docs"][:2]  # Top 2 most relevant
        for i, doc in enumerate(docs):
            relevance_note = "[HIGHEST RELEVANCE]" if i == 0 else "[LOWER RELEVANCE]"
            context_parts.append(f"Document {relevance_note} ({doc['id']}): {doc['content'][:300]}")

    # Add SQL results (compact format)
    if state.get("sql_results") and not state["sql_results"].get("error"):
        results = state["sql_results"]
        if results.get("rows"):
            # Only include first few rows to keep context small
            compact_results = {
                "columns": results["columns"],
                "rows": results["rows"][:5],  # Max 5 rows
                "error": results.get("error")
            }
            context_parts.append(f"SQL Results: {json.dumps(compact_results)}")

    context = "\n".join(context_parts) if context_parts else "No context available"

    try:
        # Generate answer
        result = synthesizer.forward(question, format_hint, context)

        state["final_answer"] = result["final_answer"]
        state["explanation"] = result["explanation"]

        # Merge citations
        existing_citations = state.get("citations", [])
        new_citations = result.get("citations", [])
        state["citations"] = list(set(existing_citations + new_citations))

        print(f"[Synthesizer] Generated answer: {state['final_answer']}")
    except Exception as e:
        print(f"[Synthesizer] Error: {e}")
        state["error"] = str(e)
        # Provide default answer based on format_hint
        state["final_answer"] = _get_default_answer(format_hint)
        state["explanation"] = "Error generating answer"

    return state


def validator_node(state: AgentState) -> AgentState:
    """Validate answer format and SQL execution"""
    format_hint = state["format_hint"]
    final_answer = state.get("final_answer")
    sql_error = state.get("sql_results", {}).get("error")

    # Check for SQL errors that can be repaired
    if sql_error and state.get("repair_count", 0) < 2:
        state["needs_repair"] = True
        print(f"[Validator] SQL needs repair: {sql_error}")
    else:
        state["needs_repair"] = False

    # Validate answer format
    is_valid = _validate_format(final_answer, format_hint)
    if not is_valid:
        print(f"[Validator] Answer format invalid, using default")
        state["final_answer"] = _get_default_answer(format_hint)

    # Calculate confidence
    confidence = 0.5  # Base confidence
    if not sql_error:
        confidence += 0.2
    if state.get("retrieved_docs"):
        confidence += 0.2
    if is_valid:
        confidence += 0.1
    state["confidence"] = min(confidence, 1.0)

    return state


def repair_node(state: AgentState) -> AgentState:
    """Attempt to repair SQL errors"""
    repair_count = state.get("repair_count", 0)
    state["repair_count"] = repair_count + 1

    error_msg = state.get("error", "")
    sql_query = state.get("sql_query", "")

    # Fix common Phi-3.5 SQL syntax errors before retry
    if sql_query:
        # Common typos the model makes
        sql_fixes = {
            'BETWEWEN': 'BETWEEN',
            'BETWEN': 'BETWEEN',
            'FORM': 'FROM',
            'WEHRE': 'WHERE',
            'WHRE': 'WHERE',
            'GROPU BY': 'GROUP BY',
            'GRUP BY': 'GROUP BY',
            'SELCT': 'SELECT',
            'SLECT': 'SELECT',
            'ORER BY': 'ORDER BY',
            'ODER BY': 'ORDER BY',
            'JOIM': 'JOIN',
            'LIMT': 'LIMIT',
            'DISTICT': 'DISTINCT'
        }

        # Apply fixes to SQL query
        for typo, correct in sql_fixes.items():
            sql_query = sql_query.replace(typo, correct)
            sql_query = sql_query.replace(typo.lower(), correct)  # Also fix lowercase variants

        state["sql_query"] = sql_query
        print(f"[Repair] Fixed SQL typos in attempt {repair_count + 1}")

    print(f"[Repair] Attempt {repair_count + 1} to fix: {error_msg}")

    # Add error context to constraints for better SQL generation
    constraints = json.loads(state.get("constraints", "{}"))
    constraints["error_context"] = error_msg
    state["constraints"] = json.dumps(constraints)

    # Clear error for retry
    state["error"] = ""

    return state


# Helper functions

def _validate_format(answer: Any, format_hint: str) -> bool:
    """Check if answer matches expected format"""
    if answer is None:
        return False

    if format_hint == "int":
        return isinstance(answer, int)
    elif format_hint == "float":
        return isinstance(answer, (int, float))
    elif format_hint.startswith("{") and format_hint.endswith("}"):
        return isinstance(answer, dict)
    elif format_hint.startswith("list"):
        return isinstance(answer, list)

    return True


def _get_default_answer(format_hint: str) -> Any:
    """Return default answer based on format hint"""
    if format_hint == "int":
        return 0
    elif format_hint == "float":
        return 0.0
    elif format_hint.startswith("{") and format_hint.endswith("}"):
        # Parse format hint to get keys
        import re
        keys = re.findall(r'(\w+):\w+', format_hint)
        return {key: None for key in keys}
    elif format_hint.startswith("list"):
        return []

    return None


# Conditional edge functions

def route_decision(state: AgentState) -> str:
    """Decide next node based on route type"""
    route = state.get("route_type", "hybrid")

    if route == "rag":
        return "retriever"
    elif route == "sql":
        return "planner"
    else:  # hybrid
        return "hybrid"


def repair_decision(state: AgentState) -> str:
    """Decide whether to repair or end"""
    if state.get("needs_repair", False) and state.get("repair_count", 0) < 2:
        return "repair"
    return "end"


# Graph Construction

def create_hybrid_graph() -> StateGraph:
    """Create the LangGraph for hybrid RAG-SQL agent"""

    # Initialize retriever and configure LLM on graph creation
    retriever.initialize()
    configure_ollama_lm()

    # Create state graph
    graph = StateGraph(AgentState)

    # Add nodes (minimum 6 required + repair = 8 total)
    graph.add_node("router", router_node)
    graph.add_node("retriever", retriever_node)
    graph.add_node("planner", planner_node)
    graph.add_node("nl_to_sql", nl_to_sql_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("validator", validator_node)
    graph.add_node("repair", repair_node)

    # Set entry point
    graph.set_entry_point("router")

    # Add hybrid handling node
    graph.add_node("hybrid_handler", handle_hybrid_node)

    # Add conditional routing from router
    graph.add_conditional_edges(
        "router",
        route_decision,
        {
            "retriever": "retriever",
            "planner": "planner",
            "hybrid": "hybrid_handler"
        }
    )

    # Add edges for hybrid path
    graph.add_edge("hybrid_handler", "planner")

    # Add edges for RAG path
    graph.add_edge("retriever", "synthesizer")

    # Add edges for SQL path
    graph.add_edge("planner", "nl_to_sql")
    graph.add_edge("nl_to_sql", "executor")
    graph.add_edge("executor", "synthesizer")

    # Synthesizer always goes to validator
    graph.add_edge("synthesizer", "validator")

    # Validator decides: repair or end
    graph.add_conditional_edges(
        "validator",
        repair_decision,
        {
            "repair": "repair",
            "end": END
        }
    )

    # Repair loops back to nl_to_sql
    graph.add_edge("repair", "nl_to_sql")

    # Compile the graph
    return graph.compile()


def handle_hybrid_node(state: AgentState) -> AgentState:
    """Special handling for hybrid routes - run both paths"""
    # First run retriever
    state = retriever_node(state)
    # Then run planner which will continue to SQL path
    return state


def run_agent(question: str, format_hint: str, question_id: str = "") -> Dict[str, Any]:
    """Run the hybrid agent on a single question"""

    # Initialize state
    initial_state = {
        "question": question,
        "format_hint": format_hint,
        "route_type": "",
        "retrieved_docs": [],
        "sql_query": "",
        "sql_results": {},
        "repair_count": 0,
        "final_answer": None,
        "citations": [],
        "confidence": 0.0,
        "explanation": "",
        "error": "",
        "constraints": "{}"
    }

    # Create and run graph
    graph = create_hybrid_graph()

    # Handle hybrid routing specially
    if question_id:
        print(f"\n{'='*50}")
        print(f"Processing: {question_id}")
        print(f"{'='*50}")

    # Run the graph
    try:
        final_state = graph.invoke(initial_state)

        # Format output according to contract
        output = {
            "id": question_id,
            "final_answer": final_state.get("final_answer"),
            "sql": final_state.get("sql_query", ""),
            "confidence": final_state.get("confidence", 0.0),
            "explanation": final_state.get("explanation", "")[:200],
            "citations": final_state.get("citations", [])
        }

        return output

    except Exception as e:
        print(f"[Agent] Fatal error: {e}")
        return {
            "id": question_id,
            "final_answer": _get_default_answer(format_hint),
            "sql": "",
            "confidence": 0.0,
            "explanation": f"Error processing question: {str(e)[:100]}",
            "citations": []
        }