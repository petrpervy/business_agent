"""
Intelligence Layer for Adaptive Agent Behavior
Handles reasoning, error recovery, and strategic planning.
"""
import os, json, sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import time

# Add parent directory to Python path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openai import OpenAI
from orchestrator.memory import memory

class TaskAnalyzer:
    """Analyzes user tasks and determines optimal strategies"""
    
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client
    
    def _assistant_instructions_and_model(self, assistant_id: str) -> Tuple[str, Optional[str]]:
        try:
            a = self.client.assistants.retrieve(assistant_id)
            instructions = getattr(a, "instructions", None) or ""
            model_name = getattr(a, "model", None)
            return instructions, model_name
        except Exception:
            return "", None
        
    def analyze_task(self, user_task: str) -> Dict[str, Any]:
        """Analyze task complexity and determine approach"""
        # Prefer Assistant API if TASK_ANALYZER_ASSISTANT_ID is provided
        assistant_id = os.getenv("TASK_ANALYZER_ASSISTANT_ID", "").strip()
        if assistant_id:
            try:
                instr, model_override = self._assistant_instructions_and_model(assistant_id)
                resp = self.client.responses.create(
                    model=(model_override or "gpt-4o-mini"),
                    input=[
                        {"role": "system", "content": instr},
                        {"role": "user", "content": user_task},
                    ],
                )
                while resp.status not in ("completed", "failed", "cancelled", "expired"):
                    time.sleep(0.5)
                    resp = self.client.responses.retrieve(resp.id)
                if resp.status == "completed":
                    text = getattr(resp, "output_text", "{}") or "{}"
                    return json.loads(text)
                else:
                    raise RuntimeError(f"Analyzer assistant status: {resp.status}")
            except Exception as e:
                print(f"Error analyzing task via Assistant API: {e}")

        # Fallback to Chat Completions with a structured JSON instruction
        prompt = f"""
        Analyze this user task and provide strategic guidance in a SINGLE JSON object with keys:
        complexity (low|medium|high), category (research|form_fill|scrape|navigation|multi_step_flow|account|other),
        estimated_actions (integer), key_websites (array of domains/URLs), potential_challenges (array),
        recommended_approach (array of 3-6 high-level actions). Do not include extra text.
        Task: "{user_task}"
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error analyzing task: {e}")
            return {
                "complexity": "medium",
                "category": "other",
                "estimated_actions": 3,
                "key_websites": [],
                "potential_challenges": [],
                "recommended_approach": "Standard web navigation approach"
            }

class ErrorRecovery:
    """Handles error recovery and alternative strategies"""
    
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client
        
    def analyze_error(self, error: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze error and suggest recovery strategy"""
        # Prefer Assistant API if ERROR_RECOVERY_ASSISTANT_ID is provided
        assistant_id = os.getenv("ERROR_RECOVERY_ASSISTANT_ID", "").strip()
        payload = {
            "error_message": error,
            "last_action": context.get("last_action") or context.get("action") or "",
            "last_selector": context.get("last_selector") or context.get("selector") or "",
            "url": context.get("url") or "",
            "dom_digest": context.get("dom_digest") or json.dumps(context.get("observation", {})),
            "plan_step": context.get("plan_step") or context.get("plan") or ""
        }
        if assistant_id:
            try:
                # Pull assistant instructions/model
                a = self.client.assistants.retrieve(assistant_id)
                instr = getattr(a, "instructions", None) or ""
                model_override = getattr(a, "model", None) or "gpt-4o-mini"
                resp = self.client.responses.create(
                    model=model_override,
                    input=[{"role": "system", "content": instr}, {"role": "user", "content": json.dumps(payload)}],
                )
                while resp.status not in ("completed", "failed", "cancelled", "expired"):
                    time.sleep(0.5)
                    resp = self.client.responses.retrieve(resp.id)
                if resp.status == "completed":
                    text = getattr(resp, "output_text", "{}") or "{}"
                    data = json.loads(text)
                    # Back-compat overlay for callers expecting severity/etc.
                    overlay = {
                        "error_type": context.get("error_type", "other"),
                        "severity": "medium",
                        "recovery_strategy": "retry",
                        "alternative_actions": data.get("recovery_steps", []),
                        "wait_time": 2,
                        "max_retries": 2
                    }
                    overlay.update(data)
                    return overlay
                else:
                    raise RuntimeError(f"ErrorRecovery assistant status: {resp.status}")
            except Exception as e:
                print(f"Error analyzing error via Assistant API: {e}")
                # fall through to completions fallback

        # Fallback to Chat Completions legacy schema
        prompt = f"""
        Analyze this browser automation error and suggest recovery in JSON with keys:
        error_type, severity, recovery_strategy, alternative_actions, wait_time, max_retries.
        Error: {error}
        Context: {json.dumps(context, indent=2)}
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error analyzing error: {e}")
            return {
                "error_type": "other",
                "severity": "medium",
                "recovery_strategy": "retry",
                "alternative_actions": [],
                "wait_time": 2,
                "max_retries": 3
            }
    
    def get_alternative_selectors(self, original_selector: str, page_context: str) -> List[str]:
        """Generate alternative CSS selectors for an element"""
        assistant_id = os.getenv("ERROR_RECOVERY_ASSISTANT_ID", "").strip()
        payload = {
            "error_message": "selector_failed",
            "last_action": "wait_or_click",
            "last_selector": original_selector,
            "url": "",
            "dom_digest": page_context,
            "plan_step": "selector_alternatives"
        }
        if assistant_id:
            try:
                a = self.client.assistants.retrieve(assistant_id)
                instr = getattr(a, "instructions", None) or ""
                model_override = getattr(a, "model", None) or "gpt-4o-mini"
                resp = self.client.responses.create(
                    model=model_override,
                    input=[{"role": "system", "content": instr}, {"role": "user", "content": json.dumps(payload)}],
                )
                while resp.status not in ("completed", "failed", "cancelled", "expired"):
                    time.sleep(0.5)
                    resp = self.client.responses.retrieve(resp.id)
                if resp.status == "completed":
                    text = getattr(resp, "output_text", "{}") or "{}"
                    data = json.loads(text)
                    return data.get("selector_alternatives", [])
            except Exception as e:
                print(f"Error getting selector alternatives via Assistant API: {e}")
                # fall through

        prompt = f"""
        Given this CSS selector that failed: "{original_selector}"
        And this page context: "{page_context}"
        Generate a JSON object {{"selectors": ["s1","s2","s3"]}} with 3 realistic alternatives only.
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            return result.get("selectors", [])
        except Exception as e:
            print(f"Error generating alternative selectors: {e}")
            return []

class StrategyPlanner:
    """Plans optimal strategies for task execution"""
    
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client
        
    def plan_execution_strategy(self, task: str, similar_experiences: List[Dict]) -> Dict[str, Any]:
        """Plan execution strategy based on task and past experiences"""
        assistant_id = os.getenv("STRATEGY_PLANNER_ASSISTANT_ID", "").strip()

        # Derive a lightweight plan_draft from similar experiences if available
        plan_draft: List[str] = []
        if similar_experiences:
            top = similar_experiences[0]
            for a in (top.get("actions") or [])[:5]:
                step_desc = a.get("function") or a.get("action") or "action"
                plan_draft.append(step_desc)

        payload = {
            "goal": task,
            "constraints": {},
            "env": {
                "max_timeout": 20000,
                "allow_list": (os.getenv("ALLOWLIST_DOMAINS", "").split(",") if os.getenv("ALLOWLIST_DOMAINS") else [])
            },
            "plan_draft": plan_draft
        }

        if assistant_id:
            try:
                a = self.client.assistants.retrieve(assistant_id)
                instr = getattr(a, "instructions", None) or ""
                model_override = getattr(a, "model", None) or "gpt-4o-mini"
                resp = self.client.responses.create(
                    model=model_override,
                    input=[{"role": "system", "content": instr}, {"role": "user", "content": json.dumps(payload)}],
                )
                while resp.status not in ("completed", "failed", "cancelled", "expired"):
                    time.sleep(0.5)
                    resp = self.client.responses.retrieve(resp.id)
                if resp.status == "completed":
                    text = getattr(resp, "output_text", "{}") or "{}"
                    data = json.loads(text)
                    return data
                else:
                    raise RuntimeError(f"Strategy planner assistant status: {resp.status}")
            except Exception as e:
                print(f"Error planning strategy via Assistant API: {e}")

        # Fallback to Chat Completions (legacy)
        experience_context = ""
        if similar_experiences:
            experience_context = "Similar successful experiences:\n"
            for exp in similar_experiences[:2]:
                experience_context += f"- Task: {exp['task']}\n"
                experience_context += f"  Actions: {len(exp['actions'])} steps\n"
                experience_context += f"  Success: {exp['success']}\n\n"

        prompt = f"""
        Create a SINGLE JSON object with keys initial_actions (array of strings), fallback_plans (array of objects with condition and actions[]), success_criteria (array of strings), timeout_strategy (object: wait_for_ms, retries, backoff_ms, give_up_condition). No prose.
        Task: "{task}"
        {experience_context}
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error planning strategy: {e}")
            return {
                "initial_actions": ["Open relevant site"],
                "fallback_plans": [],
                "success_criteria": ["Task completed"],
                "timeout_strategy": {"wait_for_ms": 15000, "retries": 2, "backoff_ms": 1000, "give_up_condition": "abort"}
            }

class AdaptiveBehavior:
    """Implements adaptive behavior based on results and context"""
    
    def __init__(self, openai_client: OpenAI):
        self.client = openai_client
        self.task_analyzer = TaskAnalyzer(openai_client)
        self.error_recovery = ErrorRecovery(openai_client)
        self.strategy_planner = StrategyPlanner(openai_client)
        
    def adapt_to_results(self, task: str, actions_taken: List[Dict], 
                        results: List[Dict], current_status: str) -> Dict[str, Any]:
        """Adapt behavior based on current results"""
        
        # Analyze what's working and what's not
        successful_actions = [a for a, r in zip(actions_taken, results) if r.get('ok')]
        failed_actions = [a for a, r in zip(actions_taken, results) if not r.get('ok')]
        
        prompt = f"""
        Adapt strategy based on current results:
        
        Original Task: "{task}"
        Current Status: {current_status}
        
        Successful Actions ({len(successful_actions)}):
        {json.dumps(successful_actions, indent=2)}
        
        Failed Actions ({len(failed_actions)}):
        {json.dumps(failed_actions, indent=2)}
        
        Provide adaptation strategy in JSON:
        {{
            "should_continue": boolean,
            "next_actions": [
                {{"action": "action_name", "reason": "why this action", "confidence": 0.0-1.0}}
            ],
            "strategy_change": "description of strategy change",
            "estimated_completion": "time estimate",
            "risk_assessment": "low|medium|high"
        }}
        """
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error adapting to results: {e}")
            return {
                "should_continue": True,
                "next_actions": [],
                "strategy_change": "Continue with current approach",
                "estimated_completion": "Unknown",
                "risk_assessment": "medium"
            }
    
    def should_retry_action(self, action: Dict, error: str, retry_count: int) -> bool:
        """Determine if an action should be retried"""
        if retry_count >= 3:
            return False
            
        # Analyze error type
        error_analysis = self.error_recovery.analyze_error(error, {"action": action, "retry_count": retry_count})
        
        if error_analysis["severity"] == "low" and retry_count < 2:
            return True
        elif error_analysis["severity"] == "medium" and retry_count < 1:
            return True
        else:
            return False
    
    def get_learning_insights(self, task: str, actions: List[Dict], 
                            results: List[Dict], success: bool) -> Dict[str, Any]:
        """Extract learning insights from task execution"""
        # Prefer Assistant API if INSIGHTS_ASSISTANT_ID is provided
        assistant_id = os.getenv("INSIGHTS_ASSISTANT_ID", "").strip()

        # Build run summary payload
        steps_executed: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        selectors_tried: List[str] = []
        for a, r in zip(actions, results):
            status = "success" if r.get("ok", True) else "fail"
            steps_executed.append({
                "action": a.get("action") or a.get("function"),
                "status": status
            })
            sel = (a.get("inputs") or {}).get("selector")
            if sel:
                selectors_tried.append(sel)
            if status == "fail":
                failures.append({"action": steps_executed[-1]["action"], "error": r.get("error", "")})

        payload = {
            "steps_executed": steps_executed,
            "failures": failures,
            "selectors_tried": selectors_tried,
            "artifacts": [],
            "outcome": "success" if success else "fail"
        }

        if assistant_id:
            try:
                a = self.client.assistants.retrieve(assistant_id)
                instr = getattr(a, "instructions", None) or ""
                model_override = getattr(a, "model", None) or "gpt-4o-mini"
                resp = self.client.responses.create(
                    model=model_override,
                    input=[{"role": "system", "content": instr}, {"role": "user", "content": json.dumps(payload)}],
                )
                while resp.status not in ("completed", "failed", "cancelled", "expired"):
                    time.sleep(0.5)
                    resp = self.client.responses.retrieve(resp.id)
                if resp.status == "completed":
                    text = getattr(resp, "output_text", "{}") or "{}"
                    return json.loads(text)
            except Exception as e:
                print(f"Error extracting insights via Assistant API: {e}")

        # Fallback to Chat Completions
        prompt = f"""
        Create a SINGLE JSON object with keys: key_learnings (array), efficiency_score (0.0-1.0), improvement_suggestions (array), pattern_identified (array), recommendations (array). No prose.
        Task: "{task}"
        Steps: {json.dumps(steps_executed)}
        Failures: {json.dumps(failures)}
        Selectors: {json.dumps(selectors_tried)}
        Outcome: {"success" if success else "fail"}
        """
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            print(f"Error extracting insights: {e}")
            return {
                "key_learnings": [],
                "efficiency_score": 0.5,
                "improvement_suggestions": [],
                "pattern_identified": [],
                "recommendations": []
            }
