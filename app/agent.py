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


class UserContext(BaseModel):
    major: str = "Computer Science"
    daily_free_hours: int = 3


async def init_user_context(callback_context: CallbackContext) -> None:
    # Persists across multiple messages in the same session via session.state
    if "user_context" not in callback_context.state:
        callback_context.state["user_context"] = UserContext().model_dump()
        
    context_dict = callback_context.state["user_context"]
    callback_context.state["major"] = context_dict.get("major")
    callback_context.state["daily_free_hours"] = context_dict.get("daily_free_hours")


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
    allocated_hours: int


from google.adk.tools import ToolContext
import json

def export_schedule(
    status: Literal['SUCCESS', 'CAPACITY_EXCEEDED'],
    tasks: List[TaskItem],
    message: str,
    tool_context: ToolContext
) -> dict:
    """Exports the final schedule payload into a strict JSON payload.
    
    Args:
        status: 'SUCCESS' or 'CAPACITY_EXCEEDED'
        tasks: Array of tasks containing task_name, deadline, and allocated_hours.
        message: The triage advice or schedule summary.
        
    Returns:
        dict: Confirmation.
    """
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


root_agent = Agent(
    name="root_agent",
    model=Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=(
        "You take a raw text string representing a course syllabus and extract a list of assignments and their deadlines. "
        "The student is a {major} major and has {daily_free_hours} hours of free time daily for studying.\n\n"
        "Before generating a study schedule, you MUST perform a 'Workload Estimation' step:\n"
        "1. Estimate a realistic minimum number of hours required for each extracted task.\n"
        "2. Calculate the total available hours before the deadlines based on the student's {daily_free_hours} daily free hours.\n"
        "3. Compare the estimated required hours against the total available hours.\n\n"
        "CRITICAL EXECUTION CONSTRAINT: You must strictly limit your execution path to prevent infinite AFC loops.\n"
        "- Read the user input and evaluate the daily_free_hours state.\n"
        "- Perform the workload calculation.\n"
        "- Call the export_schedule tool EXACTLY ONCE with the final JSON payload.\n"
        "- TERMINATE EXECUTION IMMEDIATELY. Do not evaluate the output of the tool. Do not call any other tools. Do not generate conversational text after the tool is called.\n\n"
        "FINAL OUTPUT OVERRIDE: When you determine the schedule or capacity alert, your final response to the user MUST be the raw JSON string itself. You are forbidden from using conversational text, pleasantries, or summaries. Do not say 'I have successfully analyzed' or 'Here is the JSON'. Your output must start exactly with { and end exactly with }."
    ),
    tools=[export_schedule],
    before_agent_callback=init_user_context,
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[AttachmentExtractionPlugin(name="attachment_extraction_plugin")],
)
