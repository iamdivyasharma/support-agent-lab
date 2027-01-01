"""The specialist agents: which product areas each owns, and how each describes itself on its A2A agent card.

The split follows the knowledge base: 59 of the 97 benchmark cases need policies from two or more product areas, and
the general account rules (bank_accounts) are the most-needed area of all.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentlab.rag.strategies import CATEGORIES


@dataclass(frozen=True)
class Specialist:
    key: str
    name: str
    categories: tuple[str, ...]
    description: str
    tags: tuple[str, ...]
    examples: tuple[str, ...]


SPECIALISTS = {s.key: s for s in (
    Specialist("cards", "Cards specialist", ("credit_cards", "business_credit_cards"),
               "Finds the bank's policies on personal and business credit cards: products, rewards, fees, interest, "
               "limits, eligibility.", ("credit card", "rewards", "annual fee", "APR", "business card"),
               ("Which credit card has no annual fee?", "What are the cash-back rules on the gold card?")),
    Specialist("personal_accounts", "Personal accounts specialist", ("checking_accounts", "savings_accounts"),
               "Finds policies on personal checking and savings accounts: products, interest, fees, minimum balances.",
               ("checking", "savings", "interest rate", "overdraft", "minimum balance"),
               ("Which savings account pays the most interest?", "What overdraft fee does checking charge?")),
    Specialist("business_accounts", "Business accounts specialist", ("business_checking_accounts", "business_savings_accounts"),
               "Finds policies on business checking and savings accounts: products, fees, transaction limits.",
               ("business checking", "business savings", "small business", "transaction limit"),
               ("Which business checking account suits 500 transactions a month?",)),
    Specialist("bank_policies", "Bank policies and payments specialist",
               ("bank_accounts", "customer_support", "everyone_pay", "buy_now_pay_later", "personal_subscriptions"),
               "Finds the bank-wide rules that apply across products: account opening and closing, identity, disputes, "
               "transfers, fees, the EveryonePay payment service, buy now pay later, subscriptions, support.",
               ("account rules", "disputes", "transfers", "identity", "payments", "buy now pay later"),
               ("How do I dispute a card charge?", "What are the rules for closing an account?")),
)}

GENERALIST = Specialist("generalist", "Generalist policy researcher", CATEGORIES,
                        "Finds the policies a banking support case needs across every product area (single-agent baseline).",
                        ("banking", "policies"), ("Which policies apply to this customer?",))

OWNER = {c: s.key for s in SPECIALISTS.values() for c in s.categories}
