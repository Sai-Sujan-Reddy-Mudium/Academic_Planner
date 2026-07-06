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

from typing import Optional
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
        "If the estimated required hours exceed the total available hours, you MUST NOT generate a mathematically impossible schedule. "
        "Instead, output a 'Capacity Alert' explaining why the workload is impossible given the constraints, and suggest which assignments to prioritize.\n"
        "If the workload is possible, append a study recommendation that strictly respects the {daily_free_hours} limit. "
        "Output your final response as a simple text list."
    ),
    before_agent_callback=init_user_context,
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[AttachmentExtractionPlugin(name="attachment_extraction_plugin")],
)
