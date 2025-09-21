"""
CLI entry point for retail analytics copilot.
Processes batch questions from JSONL and outputs results.
Usage: python run_agent_hybrid.py --batch input.jsonl --out output.jsonl
"""

import click
import json
from typing import Dict, Any
import sys
import os
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agent.graph_hybrid import run_agent

@click.command()
@click.option("--batch", required=True, help="Input JSONL file with questions")
@click.option("--out", required=True, help="Output JSONL file for results")
def main(batch: str, out: str) -> None:
    """Run hybrid agent on batch of questions"""

    click.echo("=" * 60)
    click.echo("Retail Analytics Copilot (DSPy + LangGraph)")
    click.echo("=" * 60)

    # Load questions from input file
    click.echo(f"\nLoading questions from: {batch}")
    questions = load_questions(batch)
    click.echo(f"Loaded {len(questions)} questions")

    if not questions:
        click.echo("No questions to process. Exiting.", err=True)
        sys.exit(1)

    # Process each question through the agent
    click.echo(f"\nProcessing questions...")
    results = []
    for i, question_data in enumerate(questions, 1):
        click.echo(f"\n[{i}/{len(questions)}] Processing: {question_data.get('id', 'unknown')}")
        result = process_question(question_data)
        results.append(result)

    # Write results to output file
    click.echo(f"\nWriting results to: {out}")
    write_results(results, out)

    # Summary
    click.echo("\n" + "=" * 60)
    click.echo(f"Complete. Processed {len(questions)} questions")
    click.echo(f"Output saved to: {out}")
    click.echo("=" * 60)

def load_questions(filepath: str) -> list:
    """Load questions from JSONL file"""
    questions = []

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        question = json.loads(line)
                        questions.append(question)
                    except json.JSONDecodeError as e:
                        click.echo(f"Warning: Skipping invalid JSON line: {e}", err=True)
    except FileNotFoundError:
        click.echo(f"Error: Input file not found: {filepath}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error reading input file: {e}", err=True)
        sys.exit(1)

    return questions

def process_question(question_data: Dict) -> Dict[str, Any]:
    """Process single question through agent graph"""

    # Extract required fields
    question_id = question_data.get("id", "unknown")
    question_text = question_data.get("question", "")
    format_hint = question_data.get("format_hint", "")

    if not question_text:
        click.echo(f"Warning: Empty question for ID {question_id}", err=True)
        return {
            "id": question_id,
            "final_answer": None,
            "sql": "",
            "confidence": 0.0,
            "explanation": "Empty question",
            "citations": []
        }

    try:
        # Process through agent
        result = run_agent(
            question=question_text,
            format_hint=format_hint,
            question_id=question_id
        )

        # Ensure ID is preserved
        result["id"] = question_id
        return result

    except Exception as e:
        click.echo(f"Error processing question {question_id}: {e}", err=True)
        return {
            "id": question_id,
            "final_answer": None,
            "sql": "",
            "confidence": 0.0,
            "explanation": f"Processing error: {str(e)[:100]}",
            "citations": []
        }

def write_results(results: list, filepath: str) -> None:
    """Write results to JSONL file"""
    try:
        # Create directory if needed
        output_dir = os.path.dirname(filepath)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # Write JSONL format
        with open(filepath, 'w', encoding='utf-8') as f:
            for result in results:
                json_line = json.dumps(result, ensure_ascii=False)
                f.write(json_line + '\n')

        click.echo(f"Results written to {filepath}")

    except Exception as e:
        click.echo(f"Error writing output file: {e}", err=True)
        sys.exit(1)

if __name__ == "__main__":
    main()