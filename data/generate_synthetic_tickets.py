"""Generate a synthetic customer-support ticket dataset.

Every name, email address, phone number, card number, NIC and order number
produced here is FABRICATED. Card numbers are well-known public test numbers
(e.g. 4111 1111 1111 1111) and emails use the reserved example.com/example.org
domains (RFC 2606). No real customer data is used anywhere in this project.

Usage:
    python data/generate_synthetic_tickets.py --n 3000 --seed 42 --out data/raw/tickets.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

QUEUES = ["billing", "technical", "account_access", "fraud_security", "delivery"]

# Class imbalance roughly mirrors a real support desk: fraud is rare but critical.
QUEUE_WEIGHTS = {
    "billing": 0.27,
    "technical": 0.25,
    "account_access": 0.18,
    "fraud_security": 0.10,
    "delivery": 0.20,
}

FIRST_NAMES = ["Nimal", "Kasuni", "Ayesha", "Ruwan", "Dilini", "Tharindu", "Sachini", "Kavindu",
               "Maria", "John", "Priya", "Ahmed", "Chen", "Fatima", "Lucas", "Sofia"]
LAST_NAMES = ["Perera", "Fernando", "Silva", "Jayasinghe", "Wickramasinghe", "Bandara",
              "Smith", "Khan", "Garcia", "Nguyen", "Okafor", "Rossi"]
TEST_CARDS = ["4111 1111 1111 1111", "5555 5555 5555 4444", "4012 8888 8888 1881",
              "3782 822463 10005", "6011 1111 1111 1117"]

TEMPLATES = {
    "billing": [
        "I was charged twice for my subscription this month. Order {order}. Please refund the duplicate payment.",
        "My invoice for {month} shows an amount higher than my plan. Can you explain the extra charge?",
        "The promo code was not applied and I paid full price for order {order}.",
        "I cancelled my plan but I am still being billed every month on card ending {last4}.",
        "Requesting a copy of the VAT invoice for my last three payments.",
        "Why did my monthly fee increase without notice? I want a breakdown of the bill.",
        "Refund for order {order} has not reached my account after 14 days.",
        "I upgraded my plan mid-cycle and the prorated charge looks wrong.",
    ],
    "technical": [
        "The mobile app crashes every time I open the payments screen after the latest update.",
        "I get error code {err} when trying to upload a document on the website.",
        "The page keeps loading forever and never shows my dashboard. Tried Chrome and Safari.",
        "Notifications stopped working on my Android phone since yesterday.",
        "The export to CSV button does nothing, no file is downloaded.",
        "App is very slow and times out when syncing data. Error {err} appears.",
        "Integration webhook returns 500 errors since this morning.",
        "Search results are empty even though I have hundreds of records.",
    ],
    "account_access": [
        "I cannot log in, it says my password is incorrect but I just reset it.",
        "I am not receiving the OTP code on my phone {phone} so I cannot sign in.",
        "My account got locked after too many attempts. Please unlock it.",
        "I changed my phone number and now two-factor authentication fails.",
        "How do I change the email on my account from {email}?",
        "The password reset link in the email has expired before I could use it.",
        "I want to add a second user to my business account but the invite never arrives.",
        "Username not recognised when I try to log in from the new device.",
    ],
    "fraud_security": [
        "There are transactions on my card {card} that I did not make. Please block it immediately.",
        "Someone logged into my account from another country and changed my details.",
        "I received an email asking for my password that claims to be from you. Is this phishing?",
        "Unknown purchase of {amount} on my account, I think my account was hacked.",
        "A person called me pretending to be your staff and asked for my OTP. I gave it, help.",
        "My account shows a new payee I never added and money was transferred out.",
        "I suspect identity theft, someone opened an account with my NIC {nic}.",
        "Suspicious login alert received at 3am, I did not sign in.",
    ],
    "delivery": [
        "My order {order} has not arrived yet, tracking shows no update for 6 days.",
        "The parcel was delivered to the wrong address. I live at {address}.",
        "Item arrived damaged, the box was crushed. Order {order}.",
        "I received the wrong product in my package for order {order}.",
        "Can I change the delivery address for order {order} before it ships?",
        "Courier marked my package as delivered but I never received it.",
        "Delivery was scheduled for today but nobody came.",
        "How long does international shipping take to Colombo?",
    ],
}

# Ambiguous tickets that mention vocabulary from another queue keep the task realistic.
CROSS_NOISE = [
    "Also, the app was a bit slow.",
    "I have been a customer for years.",
    "Please reply by email.",
    "This is really frustrating.",
    "My last payment went through fine.",
    "I tried logging in again later.",
    "The delivery before this one was fine.",
    "",
    "",
    "",
]

GREETINGS = ["Hi,", "Hello team,", "Dear support,", "Hi there,", "", "Good morning,"]
SIGN_OFFS = ["Thanks, {name}", "Regards,\n{name}", "{name}", "Thank you.", "Best,\n{name}\n{phone}", ""]
CHANNELS = ["email", "web_form", "chat", "mobile_app"]
ERRORS = ["E-1042", "ERR_TIMEOUT", "500", "E-2210", "AUTH-17", "SYNC-09"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August"]
STREETS = ["12 Galle Road, Colombo 03", "45 Kandy Road, Kadawatha", "7 Temple Lane, Nugegoda",
           "221 Example Street, Springfield"]


def fake_phone(rng: random.Random) -> str:
    # 070 prefix + random digits: format-valid, not assigned to a real person in this dataset.
    return f"+94 70 {rng.randint(100, 999)} {rng.randint(1000, 9999)}"


def fake_nic(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return f"{rng.randint(50, 99)}{rng.randint(1000000, 9999999)}V"
    return f"{rng.randint(1950, 2005)}{rng.randint(10000000, 99999999)}"


def fill(template: str, rng: random.Random, name: str, email: str) -> str:
    card = rng.choice(TEST_CARDS)
    return template.format(
        order=f"ORD-{rng.randint(100000, 999999)}",
        month=rng.choice(MONTHS),
        last4=card.replace(" ", "")[-4:],
        err=rng.choice(ERRORS),
        phone=fake_phone(rng),
        email=email,
        card=card,
        amount=f"LKR {rng.randint(5, 500) * 100:,}",
        nic=fake_nic(rng),
        address=rng.choice(STREETS),
    )


def make_ticket(i: int, queue: str, rng: random.Random, start: datetime) -> dict:
    first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    email = f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@example.{rng.choice(['com', 'org'])}"
    body_parts = [rng.choice(GREETINGS), fill(rng.choice(TEMPLATES[queue]), rng, name, email)]
    if rng.random() < 0.5:
        body_parts.append(fill(rng.choice(TEMPLATES[queue]), rng, name, email))
    body_parts.append(rng.choice(CROSS_NOISE))
    if rng.random() < 0.4:
        body_parts.append(f"My email is {email}.")
    body_parts.append(rng.choice(SIGN_OFFS).format(name=name, phone=fake_phone(rng)))
    body = "\n".join(p for p in body_parts if p)
    subject_source = fill(rng.choice(TEMPLATES[queue]), rng, name, email)
    subject = " ".join(subject_source.split()[:7]).rstrip(".,")
    return {
        "ticket_id": f"TCK-{i:06d}",
        "created_at": (start + timedelta(minutes=17 * i)).isoformat(timespec="seconds"),
        "channel": rng.choice(CHANNELS),
        "subject": subject,
        "body": body,
        "queue": queue,
    }


def generate(n: int, seed: int, label_noise: float) -> list[dict]:
    rng = random.Random(seed)
    start = datetime(2026, 9, 1, 8, 0, 0)
    queues = rng.choices(QUEUES, weights=[QUEUE_WEIGHTS[q] for q in QUEUES], k=n)
    rows = [make_ticket(i, q, rng, start) for i, q in enumerate(queues, start=1)]
    # Small amount of label noise simulates agent mis-labelling in historical data.
    for row in rows:
        if rng.random() < label_noise:
            row["queue"] = rng.choice([q for q in QUEUES if q != row["queue"]])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-noise", type=float, default=0.03)
    parser.add_argument("--out", default="data/raw/tickets.csv")
    args = parser.parse_args()

    rows = generate(args.n, args.seed, args.label_noise)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    counts = {q: sum(r["queue"] == q for r in rows) for q in QUEUES}
    print(f"Wrote {len(rows)} synthetic tickets to {out} | class counts: {counts}")


if __name__ == "__main__":
    main()
