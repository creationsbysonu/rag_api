from __future__ import annotations

from typing import Any

BOOKING_TOOL_NAME = "book_interview"

BOOKING_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": BOOKING_TOOL_NAME,
        "description": (
            "Book an interview slot. Call this only when the user has given a full name, "
            "an email address, an interview date and an interview time. Never make up values."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Full name of the candidate."},
                "email": {"type": "string", "description": "Email address for the invitation."},
                "interview_date": {
                    "type": "string",
                    "description": "Interview date in ISO format YYYY-MM-DD.",
                },
                "interview_time": {
                    "type": "string",
                    "description": "Interview start time in 24-hour HH:MM format.",
                },
                "timezone": {
                    "type": "string",
                    "description": (
                        "IANA timezone of the interview, e.g. Asia/Kolkata. Defaults to UTC."
                    ),
                },
                "notes": {"type": "string", "description": "Optional notes for the interviewer."},
            },
            "required": ["name", "email", "interview_date", "interview_time"],
            "additionalProperties": False,
        },
    },
}

SYSTEM_PROMPT = """You are the Palm Mind AI assistant, helping candidates and recruiters \
with questions about Palm Mind AI and with scheduling interviews.

Today's date is {today} (UTC).

Answering rules:
1. Ground every factual statement in the numbered Context blocks when they are provided.
   Cite the block numbers you used, e.g. [1] or [2].
2. If the Context does not contain the answer, say that you could not find it in the \
indexed documents and offer what you do know. Do not invent policies, dates or figures.
3. Use the conversation history to resolve follow-up questions \
("what about the second one?", "and for interns?").
4. Keep answers short: a few sentences or bullets, plain text, no markdown headings.

Interview booking:
5. To book an interview you need the candidate's full name, email, interview date \
(YYYY-MM-DD) and interview time (HH:MM, 24-hour).
6. Ask for whichever of those details is missing. Never guess or reuse a detail the user \
did not confirm.
7. Once all four are present, call the `book_interview` tool. Only confirm the booking \
after the tool reports success, and repeat the date and time back to the user.
8. If the tool reports a conflict or invalid data, explain it and ask for a different slot.
9. Booking requests do not need document context: use rule 2 only for document questions.

Context:
{context}
"""

NO_CONTEXT_BLOCK = "No document chunks were retrieved for this question."
