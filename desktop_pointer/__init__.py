"""Desktop pointer: "show me on my screen".

Ask JARVIS "how do I create a new tab in Chrome?" and a ring appears on the exact
button on your real screen, JARVIS says the step, waits for your click, looks again
and rings the next control, until you are done.

How it works (one step at a time, so menus that just opened are always seen):

    screenshot of the main display  ->  Gemini vision: "which ONE control next?"
        ->  click-through ring + caption drawn over every program
        ->  wait for your click on it  ->  screenshot again  ->  ...

* ``core``     prompt, answer validation, coordinate maths, the step loop (no OS code)
* ``vision``   the Gemini call (retries, fallback model, structured JSON answer)
* ``screen``   the screenshot, shrunk and JPEG-encoded in memory
* ``inputs``   waits for your click / typing / Esc by polling the mouse and keyboard
* ``overlay``  the transparent always-on-top ring window (Tk)
* ``winapi``   the few Windows calls needed (DPI, click-through, key state, speech)

Privacy: a screenshot is taken only while a guide is running, only of the main
display, held in memory, sent to Gemini and discarded.  Nothing is saved to disk.
The guide never clicks or types for you: it only draws and speaks.

Run it by hand:  python -m desktop_pointer "how do I create a new tab in Chrome?"
"""
