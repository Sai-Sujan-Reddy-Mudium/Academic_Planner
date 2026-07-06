import asyncio
from app.agent import app
from google.adk.runners import InMemoryRunner
from google.adk.sessions import InMemorySessionService
from google.genai import types

async def main():
    session_service = InMemorySessionService()
    await session_service.create_session(app_name="app", user_id="user", session_id="s1")
    runner = InMemoryRunner(agent=app.root_agent, app_name="app", session_service=session_service, plugins=app.plugins)
    
    async for event in runner.run_async(
        user_id="user", session_id="s1",
        new_message=types.Content(role="user", parts=[types.Part.from_text(text="Hello!")]),
    ):
        if getattr(event, 'is_final_response', lambda: False)():
            print(event.content.parts[0].text)
        else:
            print("Event:", event)

asyncio.run(main())
