from app.pii import detect, redact

TICKET = """Hi,
Transactions on my card 4111 1111 1111 1111 were not made by me. My OTP is 482913 and password: Hunter2!
Call me on +94 70 123 4567 or email nimal.perera7@example.com. NIC 199012345678, old NIC 901234567V.
I live at 12 Galle Road, Colombo 03. account number 001234567890. IP 10.20.30.40
Thanks,
Nimal Perera"""

SECRETS = ["4111 1111 1111 1111", "482913", "Hunter2!", "+94 70 123 4567", "nimal.perera7@example.com",
           "199012345678", "901234567V", "12 Galle Road", "001234567890", "10.20.30.40", "Nimal Perera"]


def test_all_fabricated_pii_is_removed():
    result = redact(TICKET)
    for value in SECRETS:
        assert value not in result.text, value
    for label in ["CARD", "SECRET", "PHONE", "EMAIL", "NIC", "ADDRESS", "ACCOUNT", "IP_ADDRESS", "NAME"]:
        assert result.counts.get(label), label


def test_placeholders_are_typed_and_numbered():
    result = redact("Email a@example.com or b@example.org")
    assert result.text == "Email [EMAIL_1] or [EMAIL_2]"


def test_non_pii_context_is_preserved():
    text = "Order ORD-185916 failed with error E-1042 on 2026-09-01. Charged LKR 4,500."
    assert redact(text).text == text


def test_invalid_luhn_number_is_not_treated_as_card():
    assert "CARD" not in redact("Reference 1234 5678 9012 3456").counts


def test_mapping_is_never_exposed_in_repr():
    assert "4111" not in repr(redact("card 4111 1111 1111 1111"))


def test_detect_ignores_placeholders():
    assert detect(redact(TICKET).text) == {}
