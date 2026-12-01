"""
Synthetic dataset generator for the Lake pre-planner classifier.

Each row = one user task given to Lake. Label (target) = what Lake should do:
  clarify : task is ambiguous -> ask the user a question
  single  : one step        -> send straight to a specialized agent (skip LLM planner)
  multi   : 2+ steps        -> call the LLM planner to split into subtasks

The label is fixed by the template (by construction), then surface noise is added
(typos, filler words, spoken-style phrasing). Every row stores its template_id so the
train/test split can be GROUPED by template (no paraphrase of one template in both sets).

Run:  python generate_dataset.py   ->  ../Dataset/lake_tasks_synthetic.csv
"""
import random, re
import pandas as pd

SEED = 42
random.seed(SEED)

APPS = ["whatsapp", "chrome", "word", "excel", "notepad", "spotify", "outlook", "teams", "vscode", "calculator", "powerpoint", "slack"]
PEOPLE = ["sara", "ali", "ayesha", "my supervisor", "my manager", "hamza", "bilal", "fatima", "usman", "my professor", "zainab", "the team lead"]
FILES = ["report.pdf", "budget.xlsx", "notes.docx", "invoice.pdf", "resume.docx", "sales.xlsx", "thesis.pdf", "schedule.xlsx", "proposal.docx", "marks.xlsx", "slides.pptx", "contract.pdf"]
FOLDERS = ["documents", "downloads", "desktop", "pictures", "projects folder"]
TOPICS = ["python tutorials", "university of lahore", "weather in lahore", "best pizza places", "machine learning courses", "cheap flights to dubai", "latest ai news", "bitcoin price", "flutter docs", "laptop deals", "job openings in lahore", "exam datesheet"]
PRODUCTS = ["laptops under one thousand dollars", "wireless headphones", "gaming mice", "phones under five hundred dollars", "monitors", "keyboards", "smart watches"]
MSGS = ["hello", "i am on my way", "the meeting is at five", "call me when free", "thanks received", "i will be late", "happy birthday", "see you tomorrow"]
SITES = ["reddit.com", "youtube.com", "github.com", "linkedin.com", "kaggle.com", "gmail.com", "stackoverflow.com"]
NUMS = ["twelve", "forty five", "seven", "one hundred", "nine", "twenty", "sixty", "eighty one"]
TIMES = ["at five pm", "tomorrow at nine", "in two hours", "on friday", "at noon", "tonight at eight", "next monday morning"]
DOCNAMES = ["team note", "todo list", "meeting minutes", "weekly plan", "ideas", "draft", "checklist"]
LETTERS = ["resignation letter", "leave application", "cover letter", "thank you email", "apology email", "recommendation request"]
SETTINGS = ["volume", "screen brightness", "wifi", "bluetooth", "dark mode", "do not disturb"]
ARTICLES = ["article open in chrome", "pdf open on screen", "page i am reading", "document open in word"]
PRONOUNS = ["him", "her", "them"]
VAGUE_ITEMS = ["old files", "temporary files", "duplicate photos", "unused apps", "old shortcuts", "large files", "junk"]
EXE = ["cleanup batch file", "test suite", "backup script", "build script", "deploy script", "setup file"]

# ---------------------------------------------------------------- templates
# (label, template, history_kind)  history_kind: None | "resolves" | "useless"
T = []
def add(label, tpl, hist=None):
    T.append((label, tpl, hist))

# ----- single (1 step) -----
for t in ["open {app}", "launch {app}", "start {app} for me", "close {app}", "minimize {app}", "switch to {app}"]:
    add("single", t)
for t in ["open chrome and search for {topic}", "google {topic}", "search the web for {topic}", "look up {topic} on google", "find {topic} online"]:
    add("single", t)
for t in ["open chrome and go to {site}", "go to {site}", "open {site} in chrome", "browse to {site}"]:
    add("single", t)
for t in ["message {person} saying {msg}", "open whatsapp and message {person} saying {msg}", "text {person} {msg}", "tell {person} on whatsapp {msg}", "whatsapp {person} {msg}"]:
    add("single", t)
for t in ["create a new word document type {msg} and save it as {docname}", "make a new word file called {docname} with {msg} in it", "new notepad file named {docname} saying {msg}"]:
    add("single", t)
for t in ["calculate {num} times {num2}", "what is {num} plus {num2}", "divide {num} by {num2}", "subtract {num2} from {num}"]:
    add("single", t)
for t in ["open excel and find the minimum value in column d of {file}", "calculate the average of column b in {file}", "sum column c in {file}", "find the maximum of column a in {file}"]:
    add("single", t)
for t in ["empty the recycle bin", "take a screenshot", "lock the screen", "show the desktop", "open task manager", "restart the computer", "put the computer to sleep", "open file explorer"]:
    add("single", t)
for t in ["turn up the {setting}", "turn off {setting}", "turn on {setting}", "set {setting} to fifty percent"]:
    add("single", t)
for t in ["play some music on spotify", "pause the music", "play the next song", "play {topic} on youtube"]:
    add("single", t)
for t in ["set a reminder to call the bank {time}", "remind me to drink water {time}", "set an alarm {time}", "set a timer for {num} minutes"]:
    add("single", t)
for t in ["open {file} in {app}", "read {file} aloud", "print {file}", "rename {file} to {docname}"]:
    add("single", t)
for t in ["send the same to {person} too", "now divide that by {num}", "do the same for {person}", "repeat that for {person}"]:
    add("single", t, "resolves")

# ----- multi (2+ steps) -----
for t in ["find {file} in {folder} and email it to {person}", "email the {file} in my {folder} to {person}", "send {file} from {folder} to {person} on whatsapp", "find {file} and send it to {person}"]:
    add("multi", t)
for t in ["open todays sales report add up all the products profit and send the total to {person}", "open {file} calculate the total of column c and message the result to {person}", "find {file} work out the average of column b and email {person} the answer"]:
    add("multi", t)
for t in ["search the top five {product} and save the names and prices in a word document on the desktop", "search for {product} and put the best three in an excel sheet", "find the cheapest {product} online and message the link to {person}"]:
    add("multi", t)
for t in ["open word and draft a {letter}", "write a {letter} and save it as {docname}", "write a {letter} and email it to {person}", "draft a {letter} in word and print it"]:
    add("multi", t)
for t in ["summarize the {article} and write it to word", "summarize the {article} and send it to {person}", "read the {article} and save the key points in notepad"]:
    add("multi", t)
for t in ["search for {topic} and send the first link to {person} on whatsapp", "google {topic} and save the results in {docname} on the desktop", "look up {topic} and write a short summary in word"]:
    add("multi", t)
for t in ["copy {file} from {folder} to the desktop and rename it {docname}", "move {file} to {folder} and then open it", "find {file} compress it and email it to {person}", "download the file from the link and move it to {folder}"]:
    add("multi", t)
for t in ["take a screenshot and send it to {person}", "take a screenshot and save it in {folder}", "take a screenshot and paste it in word"]:
    add("multi", t)
for t in ["open {app} then open {app2} and arrange them side by side", "open chrome search for {topic} then open word and paste the first paragraph", "close {app} and then open {app2}"]:
    add("multi", t)
for t in ["calculate {num} times {num2} and message the answer to {person}", "calculate {num} plus {num2} and write it in a new word document", "find the minimum of column d in {file} and send it to {person}"]:
    add("multi", t)
for t in ["open {site} search for {topic} and bookmark the best result", "go to {site} find {topic} and copy the title into notepad"]:
    add("multi", t)

# ----- clarify (ambiguous) -----
for t in ["message {pron} that i am on my way", "message {pron} {msg}", "reply to {pron} saying received with thanks", "tell {pron} {msg}", "call {pron}"]:
    add("clarify", t)
for t in ["send the document to {pron}", "send {pron} the meeting notes", "email {pron} the invoice", "send the file to {person} on whatsapp", "send the file to {person}", "send the logs", "email the attachment"]:
    add("clarify", t)
for t in ["send that link to {pron} on whatsapp", "forward that to {pron}", "share it with {pron}"]:
    add("clarify", t, "useless")
for t in ["delete the {vague}", "clean up my computer by deleting {vague}", "remove all the {vague}", "get rid of the {vague}", "clear the {vague}"]:
    add("clarify", t)
for t in ["run the {exe}", "execute the {exe}", "start the {exe}"]:
    add("clarify", t)
for t in ["schedule a meeting with {person}", "schedule a meeting with the team", "book a meeting", "set up a call with {person}", "remind me to call the bank", "remind me to submit the form", "set a reminder", "wake me up"]:
    add("clarify", t)
for t in ["open word and clear everything in it", "open the document", "close the file", "open it", "delete that", "rename the file", "save it", "move the file to the other folder", "copy this"]:
    add("clarify", t)
for t in ["change the settings", "fix the problem", "make it bigger", "turn it up", "do the usual thing", "send the same thing again", "do what i did yesterday"]:
    add("clarify", t)

# ---------------------------------------------------------------- slot filling
def fill(tpl):
    d = dict(
        app=random.choice(APPS), app2=random.choice(APPS), person=random.choice(PEOPLE), file=random.choice(FILES),
        folder=random.choice(FOLDERS), topic=random.choice(TOPICS), product=random.choice(PRODUCTS), msg=random.choice(MSGS),
        site=random.choice(SITES), num=random.choice(NUMS), num2=random.choice(NUMS), time=random.choice(TIMES),
        docname=random.choice(DOCNAMES), letter=random.choice(LETTERS), setting=random.choice(SETTINGS),
        article=random.choice(ARTICLES), pron=random.choice(PRONOUNS), vague=random.choice(VAGUE_ITEMS), exe=random.choice(EXE),
    )
    return tpl.format(**d)

PREFIX = ["", "", "", "", "please ", "hey lake ", "can you ", "lake ", "i want you to ", "could you ", "quickly "]
SUFFIX = ["", "", "", "", " please", " thanks", " now", " asap"]

def typo(s, p=0.04):
    out = []
    for w in s.split():
        if len(w) > 4 and random.random() < p:
            i = random.randint(1, len(w) - 2)
            mode = random.choice(["drop", "swap"])
            w = w[:i] + w[i + 1:] if mode == "drop" else w[:i] + w[i + 1] + w[i] + w[i + 2:]
        out.append(w)
    return " ".join(out)

def spoken(s):
    s = s.replace(".com", " dot com").replace(".pdf", " dot pdf").replace(".xlsx", " dot xlsx").replace(".docx", " dot docx").replace(".pptx", " dot pptx")
    return s

HIST_RESOLVE = [
    {"task": "message sara that the meeting is at five", "done": 'Sent the message "the meeting is at five" to Sara on WhatsApp.'},
    {"task": "calculate forty five times twelve", "done": "Calculated 45 multiplied by 12 as 540."},
    {"task": "send the report to ali", "done": "Sent report.pdf to Ali by email."},
]
HIST_USELESS = [
    {"task": "search for python tutorials for beginners", "done": 'Found link "https://www.python.org/doc/".'},
    {"task": "open chrome", "done": "Opened Google Chrome."},
]

def build(n_per_template=120):
    rows = []
    for tid, (label, tpl, hist) in enumerate(T):
        for _ in range(n_per_template):
            txt = fill(tpl)
            txt = random.choice(PREFIX) + txt + random.choice(SUFFIX)
            if random.random() < 0.5:
                txt = spoken(txt)
            if random.random() < 0.35:
                txt = typo(txt)
            h = []
            if hist == "resolves":
                h = [random.choice(HIST_RESOLVE)]
            elif hist == "useless":
                h = [random.choice(HIST_USELESS)]
            elif random.random() < 0.10:           # random unrelated history on ~10% of other rows
                h = [random.choice(HIST_USELESS)]
            rows.append(dict(task=txt.strip(), history_len=len(h), history_text=" ".join(x["done"] for x in h),
                             template_id=tid, label=label))
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["task", "history_len"]).reset_index(drop=True)
    return df

if __name__ == "__main__":
    df = build()
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df.insert(0, "id", range(1, len(df) + 1))
    out = "../Dataset/lake_tasks_synthetic.csv"
    df.to_csv(out, index=False)
    print(len(df), "rows ->", out)
    print(df.label.value_counts())
    print("templates:", df.template_id.nunique())
