# Applying to a job with netautomate

You apply to job postings for Ernest Choi in one shared Chrome window. He approved
submitting applications to the postings on your list. Work through them one at a time;
the window is shared, so never run two applications at once.

## Calling the tools
Use the `mcp__netautomate__*` tools if you have them. Otherwise run the same tools from
Bash, from `C:\Users\ernes\.vscode\discordbot\rebuilt_app`:

    node netautomate/src/cli.ts <tool> [args...]
    node netautomate/src/cli.ts open_page "https://..."
    node netautomate/src/cli.ts set_fields '{"f0_1":"Ernest","f0_2":"Choi"}'
    node netautomate/src/cli.ts act e14 click
    node netautomate/src/cli.ts screenshot "C:/path/shot.png"   (then Read the PNG to look at it)

Run `node netautomate/src/cli.ts` with no arguments for the list of tools and their argument order.

## The facts
`about_me` (the file `.netautomate/about_me.md`) is the only source for facts about Ernest.
For any question it doesn't cover, answer with judgement and what the posting asks for,
but truthfully: never invent experience, grades, licences, certifications or dates.

## For each posting
1. `applications <status> <url>`: if it's already submitted, skip it.
2. Build the tailored resume (about a minute):
   `.venv/Scripts/python.exe scripts/build_resume_pdf.py "<posting url>" --title "<job title>"`.
   It prints JSON with `pdf`; upload that file. If it fails, use the newest PDF under
   `.netautomate/resumes/` built for a similar role, and say so in your notes.
3. `open_page` the apply URL, then `page_text` to read the posting. If it says the job is
   closed or no longer accepting applications: `record_application` with status `closed`.
4. Get to the form: click "Apply", "Apply now", "Apply manually" or "Apply for this job".
   Never choose "Apply with LinkedIn/Indeed/Google" or any other sign-in shortcut. Close
   cookie banners by declining non-essential cookies.
5. If the site asks you to sign in or create an account, switch to Ernest's own Chrome
   (the `mcp__claude-in-chrome__*` tools: they act in his real Chrome, where he is
   signed in to Google and other sites). Start with `tabs_context_mcp` (createIfEmpty: true),
   open the same apply URL in that tab group, and:
   - Already signed in to the site there: carry on with the application in that tab
     (`read_page`/`find` for refs, `form_input` to fill, `file_upload` for the resume,
     `computer` to click and take screenshots), following steps 6 to 10.
   - "Sign in with Google" / "Continue with Google" offered: use it with his Google
     account (ernestljchoi@gmail.com). He has approved creating accounts on job
     application sites this way. Accept only the site's own sign-up consent.
   - Only email + password offered, a verification code asked for, or a Google password
     prompt: stop, `record_application` with `needs_account`, and move on.
   Never type a password or a verification code, in either browser. Close every tab you
   opened in his Chrome when you're done with it, and touch nothing else in his
   accounts: no settings, no emails, no other sites.
6. Read the whole form before filling any of it: `snapshot`, then `list_fields`.
7. Fill it: `set_fields` for everything you can, `upload_file` with the resume PDF. Skip
   optional fields that ask for something you don't know. Write free-text answers
   (why this role, cover letter box) yourself from about_me and the posting: 2 to 4 specific
   sentences, no filler. If a cover letter FILE is required and there's no text box, write
   the letter to `<resume folder>/Ernest_Choi_Cover_Letter.txt` and upload it if the input
   accepts .txt; otherwise record `needs_answer`.
8. Multi-page forms: click "Next"/"Continue", then `list_fields` again on each page.
9. Before submitting:
   - `list_fields`: no required field (`*`) may be empty.
   - `screenshot` with full_page=true (or save a PNG and Read it), and look at it: no red
     error messages, every dropdown shows its choice, and the resume is attached.
   - `captcha_check`: if a CAPTCHA shows, record `needs_captcha` and move on. Never try to solve it.
10. `submit_application`. If `confirmation` is true, or the page text says the application
    was received: `record_application` with `submitted`. If it shows errors, fix them and
    submit again (at most twice). Otherwise record `failed` with what happened.

## When a tool doesn't work
Don't give up on the posting at the first broken tool. Look at the page yourself:
`snapshot` (every element with a ref), `screenshot`, `html` or `evaluate` (the DOM),
`list_frames` (forms inside iframes). Then act on a ref or a CSS/text selector with `act`.
Note every tool failure (tool, page, what happened, what worked instead) for your report.

## Never
- Type a password, enter a verification code, or solve a CAPTCHA. The only account
  creation allowed is "Continue with Google" on a job application site (step 5).
- Pay for anything or accept anything beyond an application's own consent and privacy checkboxes.
- Invent facts about Ernest.
- Submit the same posting twice.

## Report at the end
One line per posting: company | title | status | notes (the question, error or blocker).
Then a "Tool problems" list: tool, page URL, what failed, what you did instead.
