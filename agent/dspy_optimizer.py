"""
DSPy optimization for NL-to-SQL module.
Uses BootstrapFewShot to improve SQL generation accuracy.
"""

import dspy
from dspy.teleprompt import BootstrapFewShot
from typing import List, Dict, Tuple
import json
from agent.dspy_signatures import NLToSQLModule, configure_ollama_lm
from agent.tools.sqlite_tool import SQLiteTool


# Training examples for NL-to-SQL optimization
def get_training_examples() -> List[dspy.Example]:
    """Create training examples for SQL generation"""
    examples = [
        dspy.Example(
            question="How many orders are in the database?",
            schema="Table: Orders\n  OrderID: INTEGER (PK)",
            constraints="",
            sql_query="SELECT COUNT(*) as total_orders FROM Orders"
        ),
        dspy.Example(
            question="What are the top 3 products by revenue?",
            schema="Table: Order Details\n  ProductID: INTEGER\n  UnitPrice: REAL\n  Quantity: INTEGER\n  Discount: REAL\nTable: Products\n  ProductID: INTEGER (PK)\n  ProductName: TEXT",
            constraints="",
            sql_query="SELECT p.ProductName, SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) as revenue FROM [Order Details] od JOIN Products p ON od.ProductID = p.ProductID GROUP BY p.ProductName ORDER BY revenue DESC LIMIT 3"
        ),
        dspy.Example(
            question="List all customers from Germany",
            schema="Table: Customers\n  CustomerID: TEXT (PK)\n  CompanyName: TEXT\n  Country: TEXT",
            constraints="",
            sql_query="SELECT CustomerID, CompanyName FROM Customers WHERE Country = 'Germany'"
        ),
        dspy.Example(
            question="What is the average order value?",
            schema="Table: Order Details\n  OrderID: INTEGER\n  UnitPrice: REAL\n  Quantity: INTEGER\n  Discount: REAL",
            constraints="",
            sql_query="SELECT AVG(order_total) as avg_order_value FROM (SELECT OrderID, SUM(UnitPrice * Quantity * (1 - Discount)) as order_total FROM [Order Details] GROUP BY OrderID)"
        ),
        dspy.Example(
            question="Show orders from June 1997",
            schema="Table: Orders\n  OrderID: INTEGER (PK)\n  OrderDate: TEXT",
            constraints='{"dates": ["1997-06-01", "1997-06-30"]}',
            sql_query="SELECT OrderID, OrderDate FROM Orders WHERE OrderDate >= '1997-06-01' AND OrderDate <= '1997-06-30'"
        ),
        dspy.Example(
            question="Which category has the most products?",
            schema="Table: Products\n  ProductID: INTEGER (PK)\n  CategoryID: INTEGER\nTable: Categories\n  CategoryID: INTEGER (PK)\n  CategoryName: TEXT",
            constraints="",
            sql_query="SELECT c.CategoryName, COUNT(p.ProductID) as product_count FROM Products p JOIN Categories c ON p.CategoryID = c.CategoryID GROUP BY c.CategoryName ORDER BY product_count DESC LIMIT 1"
        ),
        dspy.Example(
            question="Total revenue from Beverages category",
            schema="Table: Products\n  ProductID: INTEGER (PK)\n  CategoryID: INTEGER\nTable: Categories\n  CategoryID: INTEGER (PK)\n  CategoryName: TEXT\nTable: Order Details\n  ProductID: INTEGER\n  UnitPrice: REAL\n  Quantity: INTEGER\n  Discount: REAL",
            constraints='{"categories": ["Beverages"]}',
            sql_query="SELECT SUM(od.UnitPrice * od.Quantity * (1 - od.Discount)) as total_revenue FROM [Order Details] od JOIN Products p ON od.ProductID = p.ProductID JOIN Categories c ON p.CategoryID = c.CategoryID WHERE c.CategoryName = 'Beverages'"
        ),
        dspy.Example(
            question="Find the employee with most sales",
            schema="Table: Orders\n  OrderID: INTEGER (PK)\n  EmployeeID: INTEGER\nTable: Employees\n  EmployeeID: INTEGER (PK)\n  FirstName: TEXT\n  LastName: TEXT",
            constraints="",
            sql_query="SELECT e.FirstName, e.LastName, COUNT(o.OrderID) as sales_count FROM Orders o JOIN Employees e ON o.EmployeeID = e.EmployeeID GROUP BY e.EmployeeID ORDER BY sales_count DESC LIMIT 1"
        )
    ]

    # Set input/output fields
    for ex in examples:
        ex = ex.with_inputs("question", "schema", "constraints")

    return examples


def validate_sql(sql: str) -> bool:
    """Check if generated SQL is valid by trying to execute it"""
    if not sql or not sql.strip():
        return False

    # Basic syntax checks
    sql_upper = sql.upper()
    if not any(keyword in sql_upper for keyword in ["SELECT", "INSERT", "UPDATE", "DELETE"]):
        return False

    # Try to execute (dry run)
    try:
        with SQLiteTool() as db:
            result = db.execute_query(sql)
            return result.get("error") is None
    except:
        return False


def sql_metric(example: dspy.Example, prediction, trace=None) -> int:
    """Metric for SQL generation - 1 if valid SQL, 0 otherwise"""
    generated_sql = prediction.sql_query if hasattr(prediction, 'sql_query') else str(prediction)
    return 1 if validate_sql(generated_sql) else 0


def optimize_nl_to_sql(num_trials: int = 10) -> Tuple[NLToSQLModule, Dict]:
    """Optimize NL-to-SQL module using BootstrapFewShot"""

    # Configure Ollama
    configure_ollama_lm()

    # Create module
    nl_to_sql = NLToSQLModule()

    # Get training examples
    train_examples = get_training_examples()

    # Create optimizer
    optimizer = BootstrapFewShot(
        metric=sql_metric,
        max_bootstrapped_demos=3,
        max_labeled_demos=3,
        max_rounds=1,  # Keep simple for local model
        max_errors=5
    )

    # Compile the module
    print("Optimizing NL-to-SQL module...")
    optimized_module = optimizer.compile(nl_to_sql, trainset=train_examples[:num_trials])

    # Test on remaining examples
    test_examples = train_examples[num_trials:]
    correct = 0
    for example in test_examples:
        try:
            result = optimized_module(
                question=example.question,
                schema=example.schema,
                constraints=example.constraints
            )
            if validate_sql(result):
                correct += 1
        except:
            pass

    accuracy = correct / len(test_examples) if test_examples else 0

    metrics = {
        "training_examples": num_trials,
        "test_examples": len(test_examples),
        "test_accuracy": accuracy,
        "valid_sql_rate": accuracy
    }

    return optimized_module, metrics


def compare_before_after() -> Dict:
    """Compare performance before and after optimization"""

    configure_ollama_lm()

    # Create modules
    baseline = NLToSQLModule()
    optimized, metrics = optimize_nl_to_sql(num_trials=5)

    # Test both on same examples
    test_examples = get_training_examples()[5:8]  # Use 3 examples for testing

    baseline_correct = 0
    optimized_correct = 0

    for ex in test_examples:
        # Test baseline
        try:
            result = baseline(question=ex.question, schema=ex.schema, constraints=ex.constraints)
            if validate_sql(result):
                baseline_correct += 1
        except:
            pass

        # Test optimized
        try:
            result = optimized(question=ex.question, schema=ex.schema, constraints=ex.constraints)
            if validate_sql(result):
                optimized_correct += 1
        except:
            pass

    return {
        "baseline_accuracy": baseline_correct / len(test_examples),
        "optimized_accuracy": optimized_correct / len(test_examples),
        "improvement": (optimized_correct - baseline_correct) / len(test_examples),
        "optimization_metrics": metrics
    }


if __name__ == "__main__":
    # Run optimization comparison
    results = compare_before_after()
    print("Optimization Results:")
    print(f"  Baseline accuracy: {results['baseline_accuracy']:.1%}")
    print(f"  Optimized accuracy: {results['optimized_accuracy']:.1%}")
    print(f"  Improvement: {results['improvement']:.1%}")