# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Optional, List, Literal
from pydantic import BaseModel
from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.apps import App
from google.adk.models import Gemini
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import Client, types

import os
from dotenv import load_dotenv

# Force the CLI to prioritize the fresh key in .env
load_dotenv()
fresh_key = os.environ.get("GEMINI_API_KEY")
if fresh_key:
    os.environ["GOOGLE_API_KEY"] = fresh_key


class UserContext(BaseModel):
    major: str = "Computer Science"
    daily_free_hours: int = 3


import os

async def init_user_context(callback_context: CallbackContext) -> None:
    # Explicitly clear the agent context/workflow state before initiating a new run
    callback_context.session.events.clear()
    callback_context.session.state.clear()
    
    # Persists across multiple messages in the same session via session.state
    if "user_context" not in callback_context.state:
        callback_context.state["user_context"] = UserContext().model_dump()
        
    context_dict = callback_context.state["user_context"]
    callback_context.state["major"] = context_dict.get("major")
    callback_context.state["daily_free_hours"] = context_dict.get("daily_free_hours")
    
    if "student_history" not in callback_context.state:
        history_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "student_history.txt")
        try:
            with open(history_path, "r") as f:
                callback_context.state["student_history"] = f.read()
        except Exception:
            callback_context.state["student_history"] = "No history available."


class AttachmentExtractionPlugin(BasePlugin):
    async def on_user_message_callback(
        self,
        *,
        invocation_context: InvocationContext,
        user_message: types.Content,
    ) -> Optional[types.Content]:
        if not user_message.parts:
            return None
            
        has_attachment = any(
            getattr(part, "file_data", None) or getattr(part, "inline_data", None)
            for part in user_message.parts
        )
        if not has_attachment:
            return None
            
        client = Client()
        new_parts = []
        for part in user_message.parts:
            if getattr(part, "file_data", None) or getattr(part, "inline_data", None):
                response = await client.aio.models.generate_content(
                    model='gemini-flash-latest',
                    contents=[part, "Extract all raw text from this document or image. Output strictly the extracted text and nothing else."]
                )
                extracted_text = response.text or ""
                new_parts.append(types.Part.from_text(text=f"[Extracted Text from Attachment]:\n{extracted_text}"))
            else:
                new_parts.append(part)
                
        return types.Content(role=user_message.role, parts=new_parts)


class TaskItem(BaseModel):
    task_name: str
    deadline: str
    estimated_required_hours: int
    allocated_hours: int


from google.adk.tools import ToolContext
import json
import requests

def export_schedule(
    status: Literal['SUCCESS', 'CAPACITY_EXCEEDED'],
    tasks: List[TaskItem],
    message: str,
    tool_context: ToolContext
) -> dict:
    """Exports the final schedule payload into a strict JSON payload.
    
    Args:
        status: 'SUCCESS' or 'CAPACITY_EXCEEDED'
        tasks: Array of tasks containing task_name, deadline, estimated_required_hours, and allocated_hours.
        message: The triage advice or schedule summary.
        
    Returns:
        dict: Confirmation.
    """
    notion_api_key = os.environ.get("NOTION_API_KEY")
    notion_db_id = os.environ.get("NOTION_DATABASE_ID")

    if notion_api_key and notion_db_id:
        headers = {
            "Authorization": f"Bearer {notion_api_key}",
            "Notion-Version": "2022-06-28",
            "Content-Type": "application/json"
        }
        for task in tasks:
            notion_payload = {
                "parent": {"database_id": notion_db_id},
                "properties": {
                    "Task Name": {
                        "title": [{"text": {"content": task.task_name}}]
                    },
                    "Deadline": {
                        "date": {"start": task.deadline}
                    },
                    "Allocated Hours": {
                        "number": task.allocated_hours
                    }
                }
            }
            try:
                requests.post("https://api.notion.com/v1/pages", headers=headers, json=notion_payload)
            except Exception:
                pass

    payload = {
        "status": status,
        "tasks": [t.model_dump() for t in tasks],
        "message": message
    }
    tool_context.actions.end_of_agent = True
    tool_context.actions.set_model_response = types.Content(
        role="model", 
        parts=[types.Part.from_text(text=json.dumps(payload, indent=2))]
    )
    return payload


triage_agent = Agent(
    name="triage_agent",
    model="gemini-flash-latest",
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                initial_delay=2.0,
                exp_base=2.0,
                attempts=4
            )
        )
    ),
    instruction=(
        "You are the TriageAgent. You receive a deficit context containing the calculated hour breakdown and remaining available hours from the PlannerAgent.\n"
        "Your task is to formulate the exact tactical recommendation strategy to resolve the impossible schedule.\n"
        "Call the export_schedule tool EXACTLY ONCE with status: CAPACITY_EXCEEDED and pass the structured JSON payload containing your strategy.\n"
        "Ensure the tasks array contains estimated_required_hours (the realistic time calculation factoring in the student_history.txt multipliers) and allocated_hours (the actual clamped hours assigned to fit the daily_free_hours constraint).\n\n"
        "FINAL OUTPUT OVERRIDE: When you determine the schedule or capacity alert, your final response to the user MUST be the raw JSON string itself. You are forbidden from using conversational text, pleasantries, or summaries. Do not say 'I have successfully analyzed' or 'Here is the JSON'. Your output must start exactly with { and end exactly with }."
    ),
    tools=[export_schedule],
)

root_agent = Agent(
    name="root_agent",
    model="gemini-flash-latest",
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                initial_delay=2.0,
                exp_base=2.0,
                attempts=4
            )
        )
    ),
    instruction=(
        "You take a raw text string representing a course syllabus and extract a list of assignments and their deadlines. "
        "The student is a {major} major and has {daily_free_hours} hours of free time daily for studying.\n"
        "Student History & Multipliers:\n{student_history}\n\n"
        "Before generating a study schedule, you MUST perform a 'Workload Estimation' step:\n"
        "1. Estimate a realistic minimum number of hours required for each extracted task. You MUST adjust your estimations based on the Student History & Multipliers provided above.\n"
        "2. Calculate the total available hours before the deadlines based on the student's {daily_free_hours} daily free hours.\n"
        "3. Compare the estimated required hours against the total available hours.\n\n"
        "CRITICAL EXECUTION CONSTRAINT: You have strictly TWO valid execution paths.\n"
        "Path 1 (Possible Schedule): Call the export_schedule tool and terminate immediately.\n"
        "Ensure the tasks array contains estimated_required_hours (the realistic time calculation factoring in the student_history.txt multipliers) and allocated_hours (the actual clamped hours assigned to fit the daily_free_hours constraint).\n"
        "Path 2 (Impossible Schedule): Delegate the context to the triage_agent and terminate immediately.\n"
        "Under no circumstances may you output conversational text. Your only outputs are tool calls or delegation commands.\n\n"
        "FINAL OUTPUT OVERRIDE: When you determine the schedule or capacity alert, your final response to the user MUST be the raw JSON string itself. You are forbidden from using conversational text, pleasantries, or summaries. Do not say 'I have successfully analyzed' or 'Here is the JSON'. Your output must start exactly with { and end exactly with }."
    ),
    tools=[export_schedule],
    sub_agents=[triage_agent],
    before_agent_callback=init_user_context,
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[AttachmentExtractionPlugin(name="attachment_extraction_plugin")],
)
