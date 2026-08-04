"""Async Google Calendar client for the agent container.

The google-api-python-client library is synchronous, so we wrap all blocking
calls in asyncio.to_thread to avoid blocking the FastAPI event loop.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)


class CalendarClient:
    def __init__(self, oauth_token: dict):
        self._creds = Credentials(
            token=oauth_token.get("access_token"),
            refresh_token=oauth_token.get("refresh_token"),
            token_uri="https://oauth2.googleapis.com/token",
            client_id=oauth_token.get("client_id"),
            client_secret=oauth_token.get("client_secret"),
            scopes=[
                "https://www.googleapis.com/auth/calendar.events",
                "https://www.googleapis.com/auth/calendar.readonly",
            ],
        )
        self._service = build("calendar", "v3", credentials=self._creds)

    async def create_event(
        self,
        calendar_id: str,
        summary: str,
        start_time: str,
        end_time: str,
        description: str = "",
        timezone: str = "UTC",
    ) -> dict[str, Any]:
        def _do() -> dict[str, Any]:
            event = {
                "summary": summary,
                "description": description,
                "start": {"dateTime": start_time, "timeZone": timezone},
                "end": {"dateTime": end_time, "timeZone": timezone},
            }
            return self._service.events().insert(
                calendarId=calendar_id, body=event
            ).execute()

        result = await asyncio.to_thread(_do)
        return {"event_id": result.get("id"), "html_link": result.get("htmlLink")}

    async def update_event(
        self,
        calendar_id: str,
        event_id: str,
        summary: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
        timezone: str = "UTC",
    ) -> dict[str, Any]:
        def _do() -> dict[str, Any]:
            body: dict = {}
            if summary:
                body["summary"] = summary
            if start_time and end_time:
                body["start"] = {"dateTime": start_time, "timeZone": timezone}
                body["end"] = {"dateTime": end_time, "timeZone": timezone}
            return self._service.events().patch(
                calendarId=calendar_id, eventId=event_id, body=body
            ).execute()

        return await asyncio.to_thread(_do)

    async def delete_event(self, calendar_id: str, event_id: str) -> None:
        def _do() -> None:
            self._service.events().delete(
                calendarId=calendar_id, eventId=event_id
            ).execute()

        await asyncio.to_thread(_do)

    async def list_primary(self) -> str:
        def _do() -> dict:
            return self._service.calendars().get(calendarId="primary").execute()

        result = await asyncio.to_thread(_do)
        return result.get("id", "primary")
