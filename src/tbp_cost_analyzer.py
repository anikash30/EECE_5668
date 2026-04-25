"""
tbp_cost_analyzer.py

Minimal CostTracker implementation for the email reply pipeline.
Logs each API call with token counts and estimated cost, writes a JSON
log and a CSV report, and prints a summary at the end of a run.

Pricing is defined per 1M tokens (USD) for the models used in this project.
Update the PRICING table if OpenAI changes rates or you try a new model.
"""

from __future__ import annotations

import os
import json
import csv
import time
from typing import Any, Dict, List, Optional


# Pricing per 1M tokens in USD. Source: openai.com/api/pricing.
# Check the website for the latest numbers; these are approximate.
PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini":   {"input": 0.15,  "output": 0.60},
    "gpt-5-mini":    {"input": 0.25,  "output": 2.00},
    # Fallback if the model name is not recognized.
    "_default":      {"input": 0.50,  "output": 1.50},
}


def _price_for(model: str) -> Dict[str, float]:
    base = model.lower().split("/")[-1].strip()
    return PRICING.get(base, PRICING["_default"])


class CostTracker:
    """Minimal cost tracker. Records per-call metadata and writes reports."""

    def __init__(
        self,
        model: str,
        output_dir: str = "cost_reports",
        report_prefix: str = "run",
    ) -> None:
        self.model = model
        self.output_dir = output_dir
        self.report_prefix = report_prefix
        self.calls: List[Dict[str, Any]] = []
        self.started_at = time.time()

        os.makedirs(self.output_dir, exist_ok=True)

        self.json_path = os.path.join(self.output_dir, f"{report_prefix}_cost_log.json")
        self.csv_path = os.path.join(self.output_dir, f"{report_prefix}_cost_log.csv")
        self.summary_path = os.path.join(self.output_dir, f"{report_prefix}_cost_summary.json")

        self._pricing = _price_for(model)

    # ---- public API ------------------------------------------------------

    def log_call(
        self,
        call_type: str,
        prompt_text: str,
        response_text: str,
        scenario_id: Optional[int] = None,
        subject: Optional[str] = None,
        api_input_tokens: Optional[int] = None,
        api_output_tokens: Optional[int] = None,
    ) -> None:
        input_tokens = int(api_input_tokens) if api_input_tokens is not None else self._rough_tokens(prompt_text)
        output_tokens = int(api_output_tokens) if api_output_tokens is not None else self._rough_tokens(response_text)

        input_cost = input_tokens / 1_000_000 * self._pricing["input"]
        output_cost = output_tokens / 1_000_000 * self._pricing["output"]
        total_cost = input_cost + output_cost

        self.calls.append({
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model,
            "call_type": call_type,
            "scenario_id": scenario_id,
            "subject": subject,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "total_cost_usd": round(total_cost, 6),
            "prompt_chars": len(prompt_text or ""),
            "response_chars": len(response_text or ""),
        })

    def save(self) -> None:
        # JSON log
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(self.calls, f, indent=2, ensure_ascii=False)

        # CSV log
        if self.calls:
            fieldnames = list(self.calls[0].keys())
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for row in self.calls:
                    writer.writerow(row)

        # Aggregated summary
        summary = self._build_summary()
        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    def print_summary(self) -> None:
        s = self._build_summary()
        print("\n" + "=" * 70)
        print(f"COST SUMMARY  ({self.model})")
        print("=" * 70)
        print(f"Total calls:        {s['total_calls']}")
        print(f"Total input tokens: {s['total_input_tokens']:,}")
        print(f"Total output tokens:{s['total_output_tokens']:,}")
        print(f"Total cost (USD):   ${s['total_cost_usd']:.6f}")
        print(f"Run duration:       {s['duration_seconds']:.1f}s")
        if s["by_call_type"]:
            print("\nBy call type:")
            for ct, row in s["by_call_type"].items():
                print(f"  {ct:20s}  calls={row['calls']:3d}  "
                      f"in={row['input_tokens']:6d}  out={row['output_tokens']:6d}  "
                      f"cost=${row['cost_usd']:.6f}")
        print("=" * 70)
        print(f"Logs saved to: {self.output_dir}")

    # ---- internals -------------------------------------------------------

    def _build_summary(self) -> Dict[str, Any]:
        total_in = sum(c["input_tokens"] for c in self.calls)
        total_out = sum(c["output_tokens"] for c in self.calls)
        total_cost = sum(c["total_cost_usd"] for c in self.calls)

        by_type: Dict[str, Dict[str, Any]] = {}
        for c in self.calls:
            ct = c["call_type"] or "unknown"
            row = by_type.setdefault(ct, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
            row["calls"] += 1
            row["input_tokens"] += c["input_tokens"]
            row["output_tokens"] += c["output_tokens"]
            row["cost_usd"] += c["total_cost_usd"]

        for row in by_type.values():
            row["cost_usd"] = round(row["cost_usd"], 6)

        return {
            "model": self.model,
            "total_calls": len(self.calls),
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cost_usd": round(total_cost, 6),
            "duration_seconds": round(time.time() - self.started_at, 1),
            "by_call_type": by_type,
        }

    @staticmethod
    def _rough_tokens(text: str) -> int:
        """Fallback token estimate: ~4 chars per token. Only used if the
        OpenAI API did not return usage info."""
        if not text:
            return 0
        return max(1, len(text) // 4)
